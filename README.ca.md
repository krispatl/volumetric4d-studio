[English](README.md) · **Català**

[![Laboratori Constel·lació · Espronceda Institute of Art & Culture · Generalitat de Catalunya, Departament de Cultura](docs/media/institutions.png)](https://www.espronceda.net/ca/constellation-lab/)

![Volumetric4D Studio · Laboratori Constel·lació a Espronceda](docs/cover.ca.svg)

# Volumetric4D Studio

**Un projecte del Laboratori Constel·lació a [Espronceda](https://www.espronceda.net/ca/)**  
Direcció creativa i desenvolupament de Kris Pilcher.

Enregistra una actuació, atura un gest i camina al seu voltant. Studio transforma el vídeo en un conjunt de punts gaussians en moviment. Pots recórrer la seqüència fotograma a fotograma al navegador o situar-la a escala humana en realitat mixta.

[Configura l’estudi](#posada-en-marxa) · [Enregistra una actuació](#primera-presa) · [Explora el codi](#estructura-del-projecte) · [Notes de recerca](research/NOTES.md)

![L’Aimi aixeca un braç per damunt del cap en tres vistes sincronitzades, Classic Splat, Dust i Echo](docs/media/splat-studies.gif)

**Aimi · Una presa, tres maneres de veure-la**  
Segueix la mà de l’Aimi quan passa per damunt del cap. Classic Splat mostra el gest, Dust el descompon en partícules i Echo deixa un rastre amb les dues postures anteriors.

## R+D experimental a Espronceda

**Fins on es pot desplaçar un espectador al voltant d’un gest enregistrat des d’un sol angle?** Aquesta pregunta ens va portar d’observar el contorn de la màniga d’una ballarina a crear el prototip d’una instal·lació de realitat mixta amb tres obres.

[Llegeix l’informe de recerca i resultats](research/REPORT.md) · [Compara les mesures](research/ADAPTIVE_4DGS_2026-09-06.md) · [Segueix el procés de desenvolupament](DEVELOPMENT.md)

## Primera presa

1. Obre **New Capture** i enregistra una actuació breu o puja un vídeo. Mantén la càmera fixa i procura que les mans i els peus de l’intèrpret quedin dins de l’enquadrament.
2. Selecciona l’intèrpret i retalla la presa. Comença amb un fragment de dos segons en què es vegi un moviment clar.
3. Tria **Fidelity** per reconstruir la presa un cop enregistrada. Quan acabi el processament, obre el visor. Arrossega el ratolí per girar al voltant de la figura, fes servir la roda per apropar-t’hi o allunyar-te’n i mou el cursor de la línia de temps per examinar el gest.
4. Compara la silueta des de l’angle de gravació i des d’uns 15° a banda i banda. Fixa’t en els punys de les mànigues, els peus i els espais entre les extremitats quan l’intèrpret gira.

Amb una sola càmera, el millor resultat s’obté a prop del punt de vista original. La reconstrucció de les superfícies que queden ocultes durant tota la gravació és incerta. Per ampliar l’angle de visió, utilitza càmeres sincronitzades i calibrades amb camps de visió que se superposin. L’obra experimental de tres angles superposa reconstruccions independents amb una alineació aproximada.

## Posada en marxa

Per treballar en local amb Windows calen Python 3.11 o superior, Node.js 22.12 o superior i FFmpeg al `PATH`. Per a l’entrenament també cal una GPU NVIDIA amb eines CUDA compatibles. Executa aquestes ordres al PowerShell des de l’arrel del repositori.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\tools\install_cuda_toolchain.ps1
.\.venv\Scripts\python.exe tools\gsplat_smoke.py
cd ..\frontend
npm ci
cd ..
& ".\Launch Studio.ps1"
```

Obre [Studio](http://127.0.0.1:5173/capture) i comprova [l’estat del servidor](http://127.0.0.1:8000/health). Segueix les [instruccions per configurar el model corporal](backend/models/README.md) amb els paràmetres SMPL-X subjectes a llicència. Afegeix per separat els pesos dels models necessaris, inclòs el detector de punts de referència corporals de MediaPipe a `backend/app/models/pose_landmarker_full.task`.

## Estructura del projecte

| Etapa | Codi font | Funció |
| --- | --- | --- |
| Captura i reproducció | [Estudi web](frontend/src) | Enregistrar o pujar un vídeo, seleccionar l’intèrpret i explorar la presa amb Classic Splat i altres efectes |
| Reconstrucció | [Procés](backend/app/pipeline) · [Tasques en segon pla](backend/app/workers) | Preparar màscares i referències corporals i optimitzar els punts gaussians al llarg del temps |
| Distribució | [Exportació a Unity](backend/app/unity_export.py) | Empaquetar les dades natives 4DGS per al reproductor |
| Realitat mixta | [Paquet de Unity](unity/Packages/art.krisp.volumetric4d) | Renderitzar els punts actius segons la posició i l’orientació del visor |
| Validació | [Proves del servidor](backend/tests) · [Proves de la interfície](frontend/tests) | Comprovar la reconstrucció, l’exportació i el funcionament del visor |

## Realitat mixta amb PICO

El projecte de validació fa servir Unity 6000.3.9f1 i Android ARM64 amb Vulkan. Actualitza la referència local a l’SDK de PICO al [manifest de Unity](unity/ValidationProject/Packages/manifest.json) perquè apunti a la teva instal·lació. Prepara les teves captures abans d’executar [l’script de compilació](unity/Build-Pico.ps1). Diverses eines de desplegament contenen camins específics d’una instal·lació i requereixen un visor de destinació. Revisa els scripts del laboratori abans d’executar-los i assigna a `PICO_SERIAL` el número de sèrie del visor que vulguis utilitzar, tal com apareix a `adb devices`.

Es va instal·lar Fidelity Lab 1.5.0 en un visor PICO amb tres obres incorporades. Encara cal comprovar amb el dispositiu si es mantenen els 72 Hz i si la visió estereoscòpica és còmoda amb el visor posat. L’aplicació Preview original és independent.

## Recerca i drets

Et recomanem començar amb Fidelity. La inicialització assistida per SHARP és una línia de recerca experimental per a usos no comercials. Consulta l’[historial de desenvolupament](DEVELOPMENT.md) per conèixer els experiments, les limitacions i les notes de configuració anteriors. Els camins i les mesures que s’hi documenten corresponen a estacions de treball i preses concretes.

Aquest repositori de codi font exclou els enregistraments originals dels intèrprets, les bases de dades de les sessions, les dades privades de captura, els pesos dels models, els recursos corporals subjectes a llicència i les compilacions generades. Respecta la llicència de cada dependència i demana el consentiment dels intèrprets abans de gravar o compartir el material.
