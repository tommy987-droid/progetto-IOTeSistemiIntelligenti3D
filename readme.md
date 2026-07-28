# Progetto per esame IoT e Sistemi intelligenti 3D nel corso di Laurea Magistrale LM-32 - Ingegneria Informatica e dell’Intelligenza Artificiale Applicata

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)

## Obiettivi del Progetto
Il sistema ha lo scopo di monitorare le condizioni ambientali in tempo reale per prevedere l'imminente arrivo di precipitazioni atmosferiche (1-6 ore), azionando un sistema di allarme locale.

- Acquisizione Dati: Lettura di temperatura e umidità tramite il sensore DHT11 interfacciato con la scheda di sviluppo STM32F401 (Nucleo).

- Edge Intelligence (TinyML): Esecuzione locale di un modello di classificazione Random Forest ottimizzato per l'architettura ARM Cortex-M4.

- Attuazione: Pilotaggio di un buzzer attivo per la segnalazione acustica del rischio pioggia.

- Approccio Bare-Metal: Sviluppo software a basso livello basato esclusivamente su registri hardware e standard C.

---

## Documentazione

La documentazione del progetto si trova in un unico file **Jupyter Notebook** (`.ipynb`), presente all'interno della cartella `/Documentazione`

## Codice Bare-Metal

Il codice di progetto si trova nella path `WthNcasting/WthNcasting/Src/main.c`, mentre il codice c del modello di ml si trova nella path `WthNcasting/WthNcasting/Inc/weather_model.h`

---

## Authors

- [@tommy987-droid](https://github.com/tommy987-droid)
- [Linkedin](http://linkedin.com/in/tommasomuraca)