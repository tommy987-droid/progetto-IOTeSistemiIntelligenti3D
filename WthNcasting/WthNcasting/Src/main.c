/**
 * @file main.c
 * @brief Firmware Bare-Metal per STM32F401 - Nowcasting Meteorologico con ML (Random Forest)
 * @details Implementa un sistema completo di acquisizione non bloccante da sensore DHT11,
 *          gestione dello storico con buffer circolari, inferenza di Machine Learning
 *          tramite codice C generato da m2cgen, e una FSM (Macchina a Stati Finita) per
 *          il controllo acustico del buzzer con override manuale tramite pulsanti.
 */

#include <stdint.h>

#define __IO volatile

// ============================================================================
// MAPPA DEI REGISTRI HARDWARE (STM32F401)
// ============================================================================
#define RCC_BASE              (0x40023800UL)
#define GPIOA_BASE            (0x40020000UL)
#define GPIOC_BASE            (0x40020800UL)

#define RCC_AHB1ENR           (*(volatile uint32_t *)(RCC_BASE + 0x30))

#define GPIOA_MODER           (*(volatile uint32_t *)(GPIOA_BASE + 0x00))
#define GPIOA_OTYPER          (*(volatile uint32_t *)(GPIOA_BASE + 0x04))
#define GPIOA_OSPEEDR         (*(volatile uint32_t *)(GPIOA_BASE + 0x08))
#define GPIOA_PUPDR           (*(volatile uint32_t *)(GPIOA_BASE + 0x0C))
#define GPIOA_IDR             (*(volatile uint32_t *)(GPIOA_BASE + 0x10))
#define GPIOA_ODR             (*(volatile uint32_t *)(GPIOA_BASE + 0x14))
#define GPIOA_BSRR            (*(volatile uint32_t *)(GPIOA_BASE + 0x18))

// Definizione della struttura per il casting dei registri GPIO
typedef struct {
    __IO uint32_t MODER;
    __IO uint32_t OTYPER;
    __IO uint32_t OSPEEDR;
    __IO uint32_t PUPDR;
    __IO uint32_t IDR;
    __IO uint32_t ODR;
    __IO uint32_t BSRR;
    __IO uint32_t LCKR;
    __IO uint32_t AFR[2];
} GPIO_TypeDef;

#define GPIOC                 ((GPIO_TypeDef *) GPIOC_BASE)

// Registri di sistema SysTick per la gestione del tempo di clock
#define SysTick_CTRL          (*(volatile uint32_t *)(0xE000E010UL))
#define SysTick_LOAD          (*(volatile uint32_t *)(0xE000E014UL))
#define SysTick_VAL           (*(volatile uint32_t *)(0xE000E018UL))

// Inclusione del modello di Machine Learning transpilato in C puro (m2cgen)
#include "weather_model.h"

// ============================================================================
// CONFIGURAZIONE E PARAMETRI HARDWARE / LOGICI
// ============================================================================
#define DHT11_PIN             (1U << 1)   // Pin PA1 connesso alla linea dati del sensore DHT11
#define BUZZER_PIN            (1U << 6)   // Pin PA6 connesso al buzzer acustico
#define RAIN_BUTTON_PIN       (1U << 13)  // Pin PC13 - Pulsante di override manuale pioggia (attivo basso)
#define RESET_BUTTON_PIN      (1U << 14)  // Pin PC14 - Pulsante di reset allarme (attivo basso)

#define NUM_FEATURES          5           // Numero esatto di feature attese dal modello Random Forest
#define HISTORY_SIZE          3           // Dimensione del buffer circolare per il calcolo di delta e medie
#define PERSISTENCE_THRESHOLD 30          // Soglia di conferme consecutive necessarie per attivare l'allarme acustico
#define DEBOUNCE_DELAY_MS     50          // Tempo di debounce per i pulsanti in millisecondi

// ============================================================================
// VARIABILI GLOBALI E BUFFER DI STATO
// ============================================================================
static volatile uint32_t ms_ticks = 0;    // Tick globali incrementati ogni millisecondo dall'ISR del SysTick
static float current_temp = 0.0f;         // Ultima temperatura valida acquisita dal DHT11
static float current_rhum = 0.0f;         // Ultima umidità relativa valida acquisita dal DHT11

// Array di output del modello ML dimensionato a 2 elementi per accogliere correttamente i dati restituiti dal modello
static double model_output[2] __attribute__((aligned(8))) = {0.0, 0.0};

// Array delle feature di input allineato rigorosamente a 8 byte per compatibilità con l'architettura ARM
static double model_features[NUM_FEATURES] __attribute__((aligned(8))) = {0.0};

static uint16_t consecutive_alerts = 0;   // Contatore di persistenza dello stato di pioggia imminente

// Enumerazione degli stati della Macchina a Stati Finita (FSM) per la gestione non bloccante del buzzer
typedef enum {
    ALARM_STATE_IDLE = 0,                 // Stato di riposo: nessun allarme attivo
    ALARM_STATE_PULSE_ON,                 // Stato in cui il buzzer emette il singolo impulso acustico
    ALARM_STATE_PULSE_OFF                 // Stato di pausa tra un impulso e l'altro del pattern di allarme
} alarm_state_t;

static alarm_state_t alarm_state = ALARM_STATE_IDLE;
static uint8_t pulse_count = 0;           // Conteggio dei beep emessi nel pattern di allarme corrente
static uint32_t alarm_timer = 0;          // Timestamp di riferimento millisecondico per i timeout della FSM acustica

// Buffer storici circolari per il calcolo delle differenze temporali e della media mobile
static float temp_history[HISTORY_SIZE] = {0};
static float rhum_history[HISTORY_SIZE] = {0};
static uint8_t history_index = 0;         // Indice di scrittura corrente nel buffer circolare
static uint8_t history_filled = 0;        // Flag di riempimento iniziale del buffer
static uint8_t is_cold_start = 1;         // Flag per gestire la fase iniziale di avvio (cold start)

// ============================================================================
// GESTIONE INTERRUPT DI SISTEMA (ISR)
// ============================================================================
void SysTick_Handler(void) {
    ms_ticks++; // Incrementa il contatore globale del tempo ogni millisecondo esatto
}

// ============================================================================
// FUNZIONI DI INIZIALIZZAZIONE HARDWARE
// ============================================================================
static void FPU_Init(void) {
    // Abilita la Floating Point Unit (FPU) a singola precisione dell'architettura Cortex-M4
    volatile uint32_t *cpacr = (volatile uint32_t *)0xE000ED88;
    *cpacr |= ((3UL << 10 * 2) | (3UL << 11 * 2));
}

static void SysTick_Init(void) {
    // Configura il timer di sistema SysTick per generare un interrupt ogni 1 ms (assumendo clock a 16MHz)
    SysTick_LOAD = (16000000 / 1000) - 1;
    SysTick_VAL = 0;
    SysTick_CTRL = (1 << 2) | (1 << 1) | (1 << 0);
}

static void GPIO_Init(void) {
    // Abilita il clock per le porte GPIOA (bit 0) e GPIOC (bit 2) sul bus AHB1
    RCC_AHB1ENR |= (1 << 0) | (1 << 2);

    // Configura PA1 come Output Push-Pull per gestire la linea dati del sensore DHT11
    GPIOA_MODER &= ~(3U << (1 * 2));
    GPIOA_MODER |=  (1U << (1 * 2));
    GPIOA_OTYPER &= ~DHT11_PIN;

    // Configura PA6 come Output Push-Pull per pilotare direttamente il buzzer
    GPIOA_MODER &= ~(3U << (6 * 2));
    GPIOA_MODER |=  (1U << (6 * 2));
    GPIOA_OTYPER &= ~BUZZER_PIN;

    // Configura PC13 e PC14 come Input digitali con resistenza di Pull-Up interna abilitata
    GPIOC->MODER &= ~((3U << (13 * 2)) | (3U << (14 * 2)));
    GPIOC->PUPDR |=  ((1U << (13 * 2)) | (1U << (14 * 2)));
}

// ============================================================================
// PROTOCOLLO DI COMUNICAZIONE SENSORI (DHT11)
// ============================================================================
static int DHT11_Read_Safe(uint8_t *hum, uint8_t *temp) {
    uint8_t data[5] = {0, 0, 0, 0, 0};
    uint32_t timeout = 0;

    // Fase di Start: il microcontrollore mantiene la linea bassa per almeno 20ms per attivare il sensore
    GPIOA_MODER &= ~(3U << (1 * 2));
    GPIOA_MODER |=  (1U << (1 * 2));
    GPIOA_ODR &= ~DHT11_PIN;

    uint32_t start = ms_ticks;
    while ((ms_ticks - start) < 20);

    // Rilascia la linea impostandola in input per ricevere la risposta di riconoscimento
    GPIOA_ODR |= DHT11_PIN;
    GPIOA_MODER &= ~(3U << (1 * 2));

    for(volatile int i = 0; i < 100; i++);

    // Rileva gli impulsi di risposta a livello basso e alto inviati dal DHT11
    timeout = 0;
    while (GPIOA_IDR & DHT11_PIN) {
        if (++timeout > 10000) return 1;
    }

    timeout = 0;
    while (!(GPIOA_IDR & DHT11_PIN)) {
        if (++timeout > 10000) return 1;
    }

    timeout = 0;
    while (GPIOA_IDR & DHT11_PIN) {
        if (++timeout > 10000) return 1;
    }

    // Ciclo di campionamento dei 40 bit complessivi trasmessi dal sensore
    for (int i = 0; i < 5; i++) {
        for (int bit = 7; bit >= 0; bit--) {
            timeout = 0;
            while (!(GPIOA_IDR & DHT11_PIN)) {
                if (++timeout > 10000) return 1;
            }

            // Ritardo calibrato per discriminare la durata dell'impulso (0 logico vs 1 logico)
            for(volatile int d = 0; d < 70; d++);

            if (GPIOA_IDR & DHT11_PIN) {
                data[i] |= (1 << bit);
                timeout = 0;
                while (GPIOA_IDR & DHT11_PIN) {
                    if (++timeout > 10000) return 1;
                }
            }
        }
    }

    // Controllo di coerenza dei dati tramite somma di controllo (checksum)
    if (data[4] != (uint8_t)(data[0] + data[1] + data[2] + data[3])) {
        return 2;
    }

    *hum = data[0];
    *temp = data[2];
    return 0;
}

// ============================================================================
// ELABORAZIONE STORICO E MACHINE LEARNING
// ============================================================================
static void calculate_features(float curr_temp, float curr_rhum, double features[NUM_FEATURES]) {
    // Inizializzazione protetta del buffer storico al primo avvio per evitare delta anomali
    if (is_cold_start) {
        for (uint8_t k = 0; k < HISTORY_SIZE; k++) {
            temp_history[k] = curr_temp;
            rhum_history[k] = curr_rhum;
        }
        is_cold_start = 0;
    }

    // Inserimento dei nuovi valori all'interno del buffer circolare
    temp_history[history_index] = curr_temp;
    rhum_history[history_index] = curr_rhum;

    // Calcolo dell'indice precedente per determinare le variazioni puntuali (delta)
    uint8_t prev_index = (history_index + HISTORY_SIZE - 1) % HISTORY_SIZE;

    float temp_diff = curr_temp - temp_history[prev_index];
    float rhum_diff = curr_rhum - rhum_history[prev_index];

    // Calcolo della media mobile dell'umidità basata sulla finestra temporale definita
    float rhum_sum = 0.0f;
    for (uint8_t k = 0; k < HISTORY_SIZE; k++) {
        rhum_sum += rhum_history[k];
    }
    float rhum_rolling_mean = rhum_sum / HISTORY_SIZE;

    // Assegnazione delle feature nell'array formale richiesto dal modello predittivo
    features[0] = (double)curr_temp;
    features[1] = (double)curr_rhum;
    features[2] = (double)temp_diff;
    features[3] = (double)rhum_diff;
    features[4] = (double)rhum_rolling_mean;

    // Aggiornamento della posizione del buffer circolare
    history_index = (history_index + 1) % HISTORY_SIZE;
    if (!history_filled && history_index == 0) {
        history_filled = 1;
    }
}

// ============================================================================
// MAIN LOOP PRINCIPALE
// ============================================================================
int main(void) {
    // Inizializzazione dell'hardware di base, del coprocessore matematico e del timer di sistema
    FPU_Init();
    SysTick_Init();
    GPIO_Init();

    static uint32_t last_sample_time = 0;
    static uint32_t last_rain_button_press = 0;
    static uint32_t last_reset_button_press = 0;

    while (1) {
        // Gestione del pulsante di override manuale per la pioggia (PC13, logica attiva bassa con filtro debounce)
        if (!(GPIOC->IDR & RAIN_BUTTON_PIN)) {
            if ((ms_ticks - last_rain_button_press) >= DEBOUNCE_DELAY_MS) {
                last_rain_button_press = ms_ticks;
                consecutive_alerts = PERSISTENCE_THRESHOLD;
                alarm_state = ALARM_STATE_IDLE;
                pulse_count = 0;
            }
        }
        // Gestione del pulsante di reset generale dell'allarme (PC14, logica attiva bassa con filtro debounce)
        else if (!(GPIOC->IDR & RESET_BUTTON_PIN)) {
            if ((ms_ticks - last_reset_button_press) >= DEBOUNCE_DELAY_MS) {
                last_reset_button_press = ms_ticks;
                consecutive_alerts = 0;
                alarm_state = ALARM_STATE_IDLE;
                pulse_count = 0;
                GPIOA_BSRR = (BUZZER_PIN << 16);
            }
        }

        // Macchina a Stati Finita (FSM) non bloccante per la generazione del pattern acustico intermittente
        if (alarm_state == ALARM_STATE_PULSE_ON) {
            GPIOA_BSRR = BUZZER_PIN;
            if ((ms_ticks - alarm_timer) >= 300) {
                GPIOA_BSRR = (BUZZER_PIN << 16);
                alarm_timer = ms_ticks;
                alarm_state = ALARM_STATE_PULSE_OFF;
            }
        }
        else if (alarm_state == ALARM_STATE_PULSE_OFF) {
            if ((ms_ticks - alarm_timer) >= 300) {
                pulse_count++;
                if (pulse_count < 3) {
                    alarm_timer = ms_ticks;
                    alarm_state = ALARM_STATE_PULSE_ON;
                } else {
                    consecutive_alerts = 0;
                    pulse_count = 0;
                    alarm_state = ALARM_STATE_IDLE;
                }
            }
        }

        // Task periodico non bloccante eseguito a intervalli regolari di 2 secondi per il monitoraggio climatico
        if (alarm_state == ALARM_STATE_IDLE && ((ms_ticks - last_sample_time) >= 2000)) {
            last_sample_time = ms_ticks;

            uint8_t hum_val = 0, temp_val = 0;

            // Lettura sicura dei parametri ambientali dal sensore
            if (DHT11_Read_Safe(&hum_val, &temp_val) == 0) {
                current_rhum = (float)hum_val;
                current_temp = (float)temp_val;

                // Calcolo delle feature dinamiche basate sullo storico aggiornato
                calculate_features(current_temp, current_rhum, model_features);

                // Esecuzione dell'inferenza del modello di Machine Learning transpilato
                score(model_features, model_output);

                // Valutazione della probabilità restituita dal modello rispetto alla soglia decisionale
                if (model_output[0] >= 0.5) {
                    if (consecutive_alerts < PERSISTENCE_THRESHOLD) {
                        consecutive_alerts++;
                    }
                } else {
                    if (consecutive_alerts > 0) {
                        consecutive_alerts--;
                    }
                }

                // Controllo della persistenza per l'attivazione della segnalazione acustica di pericolo
                if (consecutive_alerts >= PERSISTENCE_THRESHOLD) {
                    pulse_count = 0;
                    alarm_timer = ms_ticks;
                    alarm_state = ALARM_STATE_PULSE_ON;
                }
            }
        }
    }
}
