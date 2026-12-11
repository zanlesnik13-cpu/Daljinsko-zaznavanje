# GeoSat Plan — Geodetska spletna platforma za daljinsko zaznavanje in GNSS planiranje

**GeoSat Plan** je modularna spletna aplikacija v **Pythonu** in **Streamlitu**, namenjena geodetsko natančni obdelavi večsenzorskih satelitskih posnetkov, analizi reliefa in naravnih nesreč, tiskalni kartografiji, 4-konstelacijskemu načrtovanju meritev GNSS ter terenski validaciji s pomočjo deterministično podprtega AI pomočnika.

Platforma združuje **5 delovnih okolij**:
1. **Posnetki, analize in relief** *(lokalno pretakanje COG preko STAC do 250 km² in oblačna obdelava GEE za večja območja)*
2. **Časovne vrste in nesreče** *(večletni trendi, $\Delta = t_2 - t_1$, Prej/Potem drsnik, Timelapse, poplave/požari/vetrolom)*
3. **Kartografija** *(tiskalne karte do 300 DPI v PDF/PNG z geodetsko koordinatno mrežo in prostim urejevalnikom postavitve)*
4. **GNSS planiranje** *(tirnice SGP4, matrika DOP, 3D model ovir OSM stavbe & drevesa + Meta/WRI 1 m Canopy + WorldCover + Sentinel-2 dinamični filter + DEM, analiza SVF ter prenos uradnih GNSS produktov)*
5. **AI pomočnik** *(3-stopenjski deterministični delovni tok + terenska validacija fotografij z EXIF GPS/kompasom)*

- **Dvojezični uporabniški vmesnik:** sproten preklop med **slovenščino (`SL`)** in **angleščino (`EN`)** v stranski vrstici (`i18n.py`).
- **Geodetski koordinatni sistemi (`geodezija_crs.py`):** slovenski državni sistem **D96/TM (`EPSG:3794`)**, stari državni sistem **D48/GK (`EPSG:3912`)**, globalni **WGS 84 (`EPSG:4326`)**, samodejni lokalni **WGS 84 / UTM (`EPSG:326xx` / `EPSG:327xx`)** po vsem svetu ter polarni stereografski projekciji za Arktiko (**`EPSG:3413`**, $\varphi \ge 70^\circ$) in Antarktiko (**`EPSG:3031`**, $\varphi \le -65^\circ$).
- **Uporabniški profili in oblačna hramba (`auth.py`, `projekti.py`, `github_sync.py`):** shranjevanje projektov, kartografskih predlog in zgodovine AI pogovorov z izbirno samodejno sinhronizacijo na GitHub.

---

## Viri podatkov in zunanji servisi

V spodnji tabeli so zbrani vsi dejanski podatkovni viri, zbirke in programski vmesniki (API), ki jih aplikacija uporablja v izvorni kodi:

| Področje / Vir | Ponudnik / API / Zbirka | Prostorska / časovna ločljivost | Namen v aplikaciji |
|---|---|---|---|
| **GNSS efemeride (načrtovanje)** | **CelesTrak / NORAD GP TLE** (`gps-ops`, `glo-ops`, `galileo`, `beidou`), propagator `sgp4` | Globalno / sprotni elementi TLE (predpomnjeni) | Izračun tirnic 4 konstelacij (GPS, GLONASS, Galileo, BeiDou), Skyplot, število vidnih satelitov in 24-urni potek DOP |
| **Vesoljsko vreme** | **NOAA SWPC** (`planetary_k_index_1m.json`, `noaa-planetary-k-index.json`) | Globalno / 1-minutno in 3-urno | Prikaz geomagnetnega indeksa $K_p$ v živo za oceno ionosferskih motenj pri GNSS izmeri |
| **Uradni GNSS produkti (naknadna obdelava)** | **CODE** (`zhw-b.s3.cloud.switch.ch`), **ESOC** (`navigation-office.esa.int`, `gssc.esa.int`), **IGS**, **GFZ**, **BKG** (`igs.bkg.bund.de`), **CDDIS** (`cddis.nasa.gov`), **SOPAC**, **WHU**: `BRDC` (RINEX v2/v3), `SP3` (`ULT`/`RAP`/`FIN`), `CLK`, `ERP`, `DCB/OSB` (`BIA`), `IONEX`, `ANTEX` (`igs20.atx`, `NGS ANTCAL ngs20.atx`) | Dnevno / 30 s – 15 min epoh (odvisno od produkta) | Večdnevni prenos uradnih orbit, ur, ionosferskih modelov in antenskih kalibracij s preverjanjem razpoložljivosti in pakiranjem v ZIP |
| **Orientacija Zemlje (EOM)** | **IERS Earth Orientation Center — Observatoire de Paris** (`hpiers.obspm.fr/eop-pc/products/matrice/rotation.php`) | Časovni korak `150 s`, `300 s`, `900 s` ali `3600 s` | Prenos transformacijskih matrik in kvaternionov orientacije Zemlje (**`ITRF → ICRF`** / ECEF → ECI) |
| **Slovenski kvazigeoid in troposfera** | **GURS / Geoservis / PROJ CDN** (`SLO_VRP2016/Koper`: `GEM`, `GRD/GRI`, `XYZ`, `si_gurs_SLO-VRP2016-Koper.tif`) in **TU Wien** (`GPT3`: `gpt3_1.grd`, `gpt3_5.grd`) | Državna mreža SLO / globalna mreža $1^\circ$ in $5^\circ$ | Referenčni višinski model za pretvorbo elipsoidnih v normalne/ortometrične višine (Leica Infinity, Trimble, QGIS) in troposferski model |
| **3D model ovir za GNSS** | **GURS / ARSO / eVode LiDAR & DMP** (3-stopenjska veriga za celotno Slovenijo: `evode.gov.si` Cikel 2/1 `.laz` → **GURS WCS** `700×700 m` `DMP` GeoTIFF → `gis.arso.gov.si` `.laz`, ter ročni uvoz **CLSS 2023–2025** `clss.si` `nDMP.tif` / `GKOT.laz`), **OpenStreetMap Overpass API** (`way/relation["building"]`, `node["natural"="tree"]`, `way["natural"="tree_row"]`), **Meta / WRI Global Canopy Height** (`projects/meta-forest-monitoring-okw37/assets/CanopyHeight` preko GEE), **ESA WorldCover** (`esa-worldcover` v200/2021), **Sentinel-2 L2A** (dinamični filter `NDVI`/`NDBI`), **Copernicus DEM GLO-30** (`cop-dem-glo-30`) | GURS LiDAR/WCS `2 m` DMR/DMP/nDSM (`±350 m`), OSM stavbe & drevesa `5 m`, Meta krošnje `1 m → 5 m max`, WorldCover `10 m`, topografski horizont `30 m` (`±5 km`) | Sinteza 3D ovir po 360° (72 sektorjev po 5°), dinamična zaznava novogradenj (OSM nad praznim LiDAR-jem) in posekov (Sentinel-2), žarkovna analiza za SVF, karta odprtega neba (`±1.4 km`) in iskanje najbližje odprte točke |
| **Satelitski posnetki (lokalno ≤ 250 km² — STAC / COG)** | **Microsoft Planetary Computer STAC API** (`planetarycomputer.microsoft.com/api/stac/v1`): `sentinel-2-l2a`, `landsat-c2-l2`, `sentinel-1-rtc`, `modis-09A1-061`, `modis-11A2-061`, `cop-dem-glo-30`, `esa-worldcover` | S2 `10–20 m` (2015–danes), Landsat `30 m` (1984–danes), S1 SAR `10 m`, MODIS `500 m–1 km` (8-dnevni), DEM `30 m` | Pretočno nalaganje oblačnih rastrov (COG) z natančnim izrezom po poligonu, izračun 13 spektralnih indeksov, LST, SAR vodne maske in GeoTIFF izvoz |
| **Velika regionalna območja (> 250 km² — oblačna obdelava)** | **Google Earth Engine (`gee_engine.py`)**: `COPERNICUS/S2_SR_HARMONIZED`, `LANDSAT/LC08–09/C02/T1_L2`, `LANDSAT/LT05–LE07/C02/T1_L2`, `MODIS/061/MOD09A1`, `CanopyHeight` | Prilagodljiva ločljivost do radija `500 km` / `1000 km` (ter `1 m → 5 m` za krošnje) | Strežniško oblačno maskiranje, brezoblačni mediani mozaiki, regionalne časovne vrste, celinske spremembe in 1 m višina krošenj za GNSS |
| **Geokodiranje in kartografske podlage** | **Photon API** (`photon.komoot.io/api/`) + **Nominatim** (`nominatim.openstreetmap.org/search`), **GURS DOF025 WMS** (`ipi.eprostor.gov.si/wms-si-gurs-dts/wms`, sloj `SI.GURS.ZPDZ:DOF025`), **Esri World Imagery**, **OpenStreetMap**, **OpenTopoMap** | GURS ortofoto Slovenija `0,25 m` (`DOF025`), globalno sprotno iskanje krajev in slojne podlage | Iskanje lokacij s samodokončanjem (`streamlit-searchbox`) in interaktivni zemljevidi (Leaflet / Folium z 1-klik preklopom na GURS DOF 0,25 m) |
| **AI pomočnik in terenska validacija** | **Google Gemini REST API** (`generativelanguage.googleapis.com/v1beta/models`: `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`), **Pillow** + **pillow-heif** | Besedilni in multimodalni pozivi (`maxOutputTokens = 8192`); fotografije `JPG`, `PNG`, `WEBP`, `HEIC/HEIF` | Usmerjanje uporabniških poizvedb, interpretacija izračunanih metrik, luščenje EXIF GPS (`0x8825`) in azimuta kompasa (EXIF/XMP) za terensko validacijo |

---

## Kako deluje ozadje programa (Arhitektura in metodologija)

Aplikacija **GeoSat Plan** sledi strogi ločitvi med uporabniškim vmesnikom (`app.py`), geodetsko-računskim jedrom in zunanjimi podatkovnimi servisi. Vseh 5 delovnih okolij uporablja skupno območje zanimanja (AOI) in enoten koordinatni podsistem (`geodezija_crs.py`).

### 1. Posnetki, analize in relief (`stac_loader.py`, `gee_engine.py`, `analize.py`, `relief.py`, `map_overlay.py`)
- **Določitev območja zanimanja (AOI):** interaktivni zemljevid s klikom in logaritemskim drsnikom radija (od lokalnega merila do 500 km / 1000 km), risanje poligona/pravokotnika (`folium.plugins.Draw`), ročni vnos koordinat (`D96/TM`, `D48/GK`, `WGS84`, `UTM`), iskanje krajev (**Photon + Nominatim**) ali nalaganje datoteke **GeoJSON** z natančnim rastrskim izrezom (`rioxarray.rio.clip`).
- **Hibridni pogon STAC / GEE:** za lokalna območja do **250 km²** (`STAC_MAX_OPTICAL_KM2 = 250.0`) aplikacija pretaka kalibrirane COG rastre neposredno iz Microsoft Planetary Computer; za večja regionalna ali celinska območja (**> 250 km²**) samodejno ali na zahtevo preklopi na strežniško obdelavo v **Google Earth Engine** (`gee_engine.py`).
- **Spektralne in radarske analize:** 13 standardiziranih produktov (**NDVI**, **EVI**, **SAVI**, **NDMI**, **NDRE**, **NDWI**, **MNDWI**, **NDSI** s snežno mejo in zaznavo proglacialnih jezer, **NDBI**, **BSI**, **NBR**, **BAI**, **LST [°C]**), brezoblačni mediani mozaiki, spektralni podpis točke (`490–2190 nm`), hitra 4-razredna raba tal (`ha` in `%`), za **Sentinel-1 SAR** pa dinamična maska vodnih površin/poplav (`VV < prag [dB]`).
- **Analiza reliefa (`relief.py`):** iz Copernicus DEM GLO-30 izračuna naklon (slope), ekspozicijo (aspect), senčeni relief (hillshade) in vzdolžni višinsko-indeksni profil **A → B**.

### 2. Časovne vrste in nesreče (`casovne_vrste.py`, `nesrece.py`)
- **Vzporedna obdelava časovnih vrst:** 4-nitno pretakanje (`ThreadPoolExecutor`) z ločevanjem arhivskih vizualnih posnetkov pred letom 1990 od radiometrično zanesljive osnove ($\ge 1990$) za kvantitativne trende in izračun sprememb.
- **Zaznava sprememb ($\Delta = t_2 - t_1$):** natančna pikselska poravnava (`rioxarray.reproject_match`), primerjava izbranih datumov $t_1$ in $t_2$, interaktivni drsnik **Prej / Potem** (Leaflet 1.9.4), vizualni **Timelapse (GIF)** z možnostjo ročnega izločanja posameznih sličic ter večsenzorska fuzija (**Landsat + Sentinel-2**).
- **Hitra ocena naravnih nesreč (`nesrece.py`):** namenski delovni tokovi za **poplave** (Sentinel-1 SAR razlika povratnega sipa), **požare** (`dNBR` po klasifikaciji USGS) in **vetrolom / krčenje gozdov** ($\Delta\text{NDVI}$) s preračunom prizadetih površin v hektarjih.

### 3. Kartografija (`kartografija.py`)
- **QGIS-u podoben urejevalnik tiskalnih kart:** neposreden prenos katerega koli aktivnega sloja iz okolij 1, 2 ali 5 (vključno s sloji GEE) v pripravo za tisk pri **300 DPI** (izvoz v **PDF** in **PNG**).
- **Geodetski elementi karte:** metrična koordinatna mreža (`D96/TM` ali lokalni `UTM`), grafično merilo, 6 slogov oznake severa, dinamična barvna legenda, pregledna vstavna karta (locator map), nalaganje lastnih simbolov ter prosto X/Y pozicioniranje kartografskih elementov.

### 4. GNSS planiranje (`gnss_plan.py`, `gnss_ephemerides.py`)
Modul je zasnovan kot celovito orodje za pripravo geodetske terenske izmere GNSS in naknadno obdelavo (post-processing):
- **Propagacija tirnic SGP4 in topocentrična geometrija:** iz tekočih elementov **CelesTrak / NORAD GP TLE** (`GPS`, `GLONASS`, `Galileo`, `BeiDou`) knjižnica `sgp4` izračuna položaje satelitov v TEME/ECEF ter jih preslika v lokalni topocentrični sistem **ENU** glede na izbrano točko in višino antene (ob nedosegljivosti omrežja služi nominalni Walkerjev model kot rezerva).
- **Matrika geometrije in faktorji DOP:** za vsako epoho in vidne satelite nad masko zakritja se sestavi matrika smernih kosinusov $\mathbf{H}$ (enotski vektorji satelitov v ENU ter stolpec enic za odmik ure sprejemnika) in kofaktorska matrika $\mathbf{Q} = (\mathbf{H}^T \mathbf{H})^{-1}$, iz katere se neposredno izračunajo **HDOP**, **VDOP**, **PDOP** in **GDOP** za 24-urno obdobje (z zaznavanjem izpadov pri $< 4$ satelitih) ter optimalno časovno okno meritve.
- **Večvirni 3D model ovir in žarkovna analiza (ray-casting) po 360°:**
  1. **Stavbe (`5 m` mreža):** vektorski tlorisi stavb iz **OpenStreetMap Overpass API** z dejanskimi višinami (`height`, `building:levels` ali tipom objekta) v radiju `380 m` in ločeno obravnavo bližnjega polja (`35 m`). Uporaba dejanskih tlorisov preprečuje napačno označevanje cest, trgov in stadionov kot ovir.
  2. **Vegetacija (`10 m`):** drevesna pokrovnost iz **ESA WorldCover 10 m** (razred `10`) v kombinaciji s Sentinel-2 indeksi, kar preprečuje napačno klasifikacijo travnikov kot gozda.
  3. **Topografski horizont (`30 m`):** profil okoliškega reliefa iz **Copernicus DEM GLO-30** do oddaljenosti **$\pm 5\text{ km}$**.
  4. **Izračun SVF in iskanje odprte točke:** žarkovna analiza v **72 azimutnih sektorjih po $5^\circ$** določi efektivni kot zakritja $\alpha(\text{Az})$ v vsaki smeri, izračuna **Sky View Factor (SVF)**, oceni tveganje za večpotje (*multipath*), izdela karto odprtega neba (*Open-Sky*) v obsegu **$\pm 1.4\text{ km}$** ter samodejno poišče **najbližjo odprto točko** za postavitev GNSS sprejemnika.
- **Vesoljsko vreme in prenos uradnih produktov (`gnss_ephemerides.py`):** sprotno preverjanje geomagnetnega indeksa **$K_p$ (NOAA SWPC)** ter večdnevni prenos uradnih GNSS produktov za naknadno obdelavo (**CODE**, **ESOC**, **IGS**, **GFZ**, **BKG/CDDIS/SOPAC/WHU**: `BRDC v2/v3`, `SP3 ULT/RAP/FIN`, `CLK`, `ERP`, `DCB/OSB`, `IONEX`, `ANTEX`), **IERS EOM (`ITRF → ICRF`)** s korakom `150 s / 300 s / 900 s / 3600 s`, slovenskega kvazigeoida **`SLO_VRP2016/Koper`** (`GEM`, `GRD/GRI`, `XYZ`) in troposferskega modela **`GPT3`** z enokliknimi geodetskimi predlogami in izvozom v ZIP.
- **Večtočkovno načrtovanje in 3D tahimetrična optična vidnost (`analyze_multipoint_gnss_and_los`, `compute_3d_tachymetry_los`):** preklop na način **`Več točk / Območje izmere (GNSS + tahimeter)`** omogoča hkratno razvrstitev več kandidatk (`T1..Tn`, s klikom na zemljevid, generatorjem mreže v narisanem poligonu ali uvozom koordinat) na skupni 3D mreži ovir, izračun 3D optične vidnosti (*Line-of-Sight*, korak `2 m`, ukrivljenost Zemlje in refrakcija `k = 0,13`) med vsemi pari točk, preverjanje povezanosti poligonske mreže ter priporočila ekscentričnih GNSS navezav za tahimeter.

### 5. AI pomočnik (`ai_pomocnik.py`)
AI pomočnik deluje po **strogo ločenem 3-stopenjskem determinističnem postopku**, ki preprečuje haluciniranje številčnih podatkov:
1. **Stopenjsko usmerjanje (Router):** jezikovni model (**Google Gemini** — prednostna veriga `gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.6-flash` s samodejnim preklopom med brezplačnim in plačljivim ključem ter zaščito pred predčasnim odrezom odgovora pri `maxOutputTokens = 8192`) razčleni naravno-jezikovno vprašanje v strukturiran izvedbeni načrt (lokacija, senzorji, časovno okno, analitični modul). Brez API ključa deluje vgrajeni lokalni razčlenjevalnik.
2. **Deterministični izračun v Pythonu:** vsi dejanski izračuni (STAC, GEE, spektralni indeksi, $\Delta$ karte, DEM, GNSS SGP4/DOP/SVF, prenos efemerid) se izvedejo izključno v determinističnih Python modulih. Model nikoli ne izmišlja površin, indeksov, koordinat ali datumov.
3. **Strokovna interpretacija in ponovljivost (*Zero-LLM Replay*):** jezikovni model prejme preverjen JSON povzetek izračunanih metrik in pripravi strokovno poročilo, pri čemer se parametri izvedbe shranijo (`replay_spec`), kar omogoča kasnejšo ponovno vizualizacijo kart in grafov brez ponovnega klica LLM.
- **Terenska validacija fotografij (EXIF Ground-Truthing):** pri nalaganju terenskih fotografij (`JPG`, `PNG`, `WEBP`, `HEIC/HEIF` preko `Pillow` + `pillow-heif`) sistem samodejno prebere GPS koordinate iz EXIF pod-IFD (`0x8825`), azimut kompasa (EXIF/XMP), višino in datum, pretvori lokacijo v **D96/TM**, pridobi dejanske satelitske podatke za to točko (**Sentinel-2**, **ESA WorldCover 10 m**, **Copernicus DEM**) ter omogoči neposreden skok z istimi koordinatami v modul **GNSS planiranje**.

---

## Geodetska in radiometrična natančnost

| Lastnost | Implementacija v kodi |
|---|---|
| **Koordinatni sistemi (CRS)** | `EPSG:3794` (D96/TM v Sloveniji), `EPSG:3912` (D48/GK za vnos/pretvorbo točk), `EPSG:4326` (WGS84, strogi vrstni red `(lon, lat)`), samodejni globalni `WGS 84 / UTM` (`EPSG:326xx` / `327xx`), polarni stereografski projekciji `EPSG:3413` ($\varphi \ge 70^\circ$) in `EPSG:3031` ($\varphi \le -65^\circ$) |
| **Sentinel-2 L2A kalibracija** | Samodejno zaznavanje ESA Processing Baseline `>= 04.00`: $\rho = (\text{DN} - 1000) / 10000$, sicer $\text{DN} / 10000$, omejeno na $[0, 1]$ (`float32`); oblačna maska `SCL` izloča razrede `{0, 1, 3, 8, 9, 10}` |
| **Landsat C2 L2 kalibracija** | Optična odbojnost: $\rho = \text{DN} \times 0.0000275 - 0.2$; termalna temperatura površja: $\text{LST} = \text{DN} \times 0.00341802 + 149.0 - 273.15\ [^\circ\text{C}]$; bitna maska `QA_PIXEL` (`(qa & 0b11110) != 0` in fill bit 0) ter izločanje Landsat 7 SLC-off |
| **MODIS 11A2 LST & 09A1 SR** | Termalna pretvorba `modis-11A2-061`: $\text{LST} = \text{DN} \times 0.02 - 273.15\ [^\circ\text{C}]$ (z maskiranjem polnilnih vrednosti $\le 0$ in $\ge 65535$ v `NaN`); 8-dnevni mozaik odbojnosti `modis-09A1-061` |
| **Sentinel-1 SAR RTC** | Pretvorba linearnega povratnega sipa v decibele: $\sigma^0_{\text{dB}} = 10 \cdot \log_{10}(\max(\text{val}, 10^{-6}))$ (`float32`), razmerje `VV/VH [dB] = VV_dB − VH_dB` |
| **Spektralni indeksi (13 produktov)** | `NDVI`, `EVI`, `SAVI`, `NDMI`, `NDRE` (RedEdge1), `NDWI`, `MNDWI`, `NDSI` (z GLIMS vodno korekcijo in zaznavo proglacialnih jezer), `NDBI`, `BSI`, `NBR`, `BAI`, `LST` |
| **Oblačno robustni RGB razteg** | Skupni (*joint*) razteg naravnih RGB kanalov `compute_joint_rgb_stretch_bounds` / `stretch_natural_rgb_01` na podlagi 2.–96. percentila svetlosti neoblačnih pikslov z enotno gama korekcijo ($\gamma = 1.18$), kar preprečuje barvne odtenke na zimskih in delno oblačnih posnetkih |
| **Rastrski izrez in poravnava** | Natančen izrez po poligonu (`rioxarray.rio.clip`) in 1-na-1 pikselska poravnava za izračun sprememb (`rioxarray.reproject_match`), 1800 px RGBA prekrivala (`EPSG:3857`) za interaktivne zemljevide |

---

## Aktualna struktura repozitorija

```text
.
├── .devcontainer/
│   └── devcontainer.json       # Nastavitev za GitHub Codespaces (samodejna namestitev in zagon)
├── .streamlit/
│   ├── config.toml             # Svetla kartografska tema uporabniškega vmesnika
│   └── secrets.toml.example    # Predloga za konfiguracijo ključev (st.secrets)
├── app.py                      # Glavna Streamlit aplikacija s 5 delovnimi okolji
├── geodezija_crs.py            # CRS pretvorbe (D96/TM, D48/GK, WGS84, auto-UTM, polar), AOI, rio.clip, GeoTIFF
├── stac_loader.py              # Planetary Computer STAC & COG nalaganje (S2, Landsat, S1, MODIS, DEM) in RGB razteg
├── gee_engine.py               # Strežniška obdelava velikih območij (> 250 km²) preko Google Earth Engine
├── analize.py                  # Oblačne maske (SCL/QA_PIXEL), 13 spektralnih indeksov, LST, NDSI, SAR vodna maska
├── casovne_vrste.py            # 4-nitne vzporedne časovne vrste, Timelapse GIF, mediani mozaiki in Δ spremembe
├── relief.py                   # Copernicus DEM GLO-30 analiza reliefa (naklon, ekspozicija, senčenje, profil A→B)
├── nesrece.py                  # Hitra analiza naravnih nesreč (poplave SAR, požari dNBR, vetrolom ΔNDVI)
├── kartografija.py             # Tiskalna kartografija do 300 DPI (PDF/PNG), prosti X/Y urejevalnik, mreža, merilo
├── map_overlay.py              # 1800 px RGBA prekrivala in interaktivni Leaflet/Folium zemljevidi (vključno s Prej/Potem)
├── gnss_plan.py                # GNSS planiranje: CelesTrak SGP4, DOP, 3D ovire (LiDAR + OSM + Meta + WorldCover + DEM), SVF, NOAA Kp
├── gnss_ephemerides.py         # Prenos uradnih GNSS produktov (SP3/CLK/ERP/IONEX/ANTEX), IERS EOM, SLO_VRP2016, GPT3
├── lidar_gurs.py               # Samodejni prenos ARSO/GURS LiDAR (.laz, D96/TM) + 2 m DMR/DMP/nDSM in sloj sprememb
├── arso_lidar_blocks_d96.json.gz # Indeks vseh 21.268 slovenskih 1×1 km listov D96/TM -> blok b_XX (ARSO LiDAR)
├── ai_pomocnik.py              # 3-stopenjski AI pomočnik (Gemini API + lokalni parser), zero-LLM replay, EXIF Ground-Truthing
├── projekti.py                 # Shranjevanje uporabniških projektov, kartografskih predlog in AI pogovorov
├── auth.py                     # Uporabniška prijava, profili in podpisane 30-dnevne seje
├── github_sync.py              # Izbirna oblačna sinhronizacija uporabniških podatkov v GitHub repozitorij
├── i18n.py                     # Dvojezični slovar uporabniškega vmesnika (SL / EN)
├── test_step1.py               # Osnovni validacijski testi za geodetsko jedro in nalaganje
├── packages.txt                # Sistemski Debian paketi (GDAL, PROJ, GEOS, pisave) za Streamlit Community Cloud
├── requirements.txt            # Python odvisnosti
├── CHANGELOG.md                # Kronološki dnevnik razvoja platforme
└── README.md                   # Dokumentacija platforme
```

---

## Lokalni zagon in objava na Streamlit Community Cloud

### 1. Lokalni zagon

Zahtevan je **Python 3.11+**. Na sistemu Linux/macOS (ali v WSL) so za knjižnice `rasterio`/`pyproj`/`shapely` priporočeni sistemski paketi iz [`packages.txt`](packages.txt).

```bash
git clone https://github.com/zanlesnik13-cpu/Daljinsko-zaznavanje.git
cd Daljinsko-zaznavanje

python -m venv .venv

# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app.py
```

Za lokalno uporabo opcijskih zunanjih servisov (Gemini, GEE, GitHub sinhronizacija, NASA CDDIS) kopirajte predlogo `.streamlit/secrets.toml.example` v `.streamlit/secrets.toml` (datoteka je v `.gitignore` in se ne pošilja v Git).

### 2. Objava na Streamlit Community Cloud

1. Povežite ta GitHub repozitorij na [share.streamlit.io](https://share.streamlit.io) z glavno datoteko **`app.py`**.
2. Streamlit Community Cloud samodejno namesti Python odvisnosti iz `requirements.txt` ter sistemske knjižnice (GDAL/PROJ/GEOS/pisave) iz `packages.txt`.
3. V **App Settings → Secrets** po potrebi dodajte izbirne ključe po spodnji predlogi (aplikacija deluje tudi brez njih za vse lokalne STAC/DEM/GNSS analize):

```toml
# Izbirno: Google Gemini API za AI pomočnika (podpira samodejni preklop Free -> Paid)
GEMINI_API_KEY_FREE = ""
GEMINI_API_KEY_PAID = ""
# Ali enojni ključ:
# GEMINI_API_KEY = ""

# Izbirno: Google Earth Engine za velika regionalna območja (> 250 km²)
GEE_PROJECT_ID = ""
GEE_SERVICE_ACCOUNT_JSON = '''{"type":"service_account", ...}'''

# Izbirno: GitHub oblačna sinhronizacija uporabniških profilov, projektov in AI pogovorov
GITHUB_TOKEN = ""
GITHUB_REPO = "zanlesnik13-cpu/Daljinsko-zaznavanje"
GITHUB_BRANCH = "main"

# Izbirno: podpisovanje 30-dnevne prijavne seje in dostop do NASA CDDIS GNSS arhiva
DZ_SESSION_SECRET = ""
NASA_EARTHDATA_TOKEN = ""
```

---

## Dnevnik sprememb

Podroben kronološki pregled razvoja platforme po datumih, kategorijah in prizadetih modulih je na voljo v datoteki **[`CHANGELOG.md`](CHANGELOG.md)**.

---

## Načrtovane nadgradnje za magistrsko nalogo

- **GURS LiDAR (DMR/DMP 1 m) in dinamična zaznava sprememb:** vključitev slovenskega aerolaserskega skeniranja (ALS) za podmetrski model terena in krošenj ter veččasovno analizo volumskih in strukturnih sprememb.
- **Visokoločljivostni ortofoto (GURS DOF) in PlanetScope:** integracija državnega ortofota (0.25–0.5 m) ter dnevnih komercialnih/raziskovalnih posnetkov PlanetScope (3 m) za natančno validacijo objektov in mikro-sprememb.
- **Večtočkovno GNSS planiranje in vidnost za tahimetrijo (Line-of-Sight):** hkratno načrtovanje geodetske mreže (bazne linije, statična/RTK strategija) z 3D analizo medsebojne vidnosti med stojišči in orientacijskimi točkami.
- **Avtomatizirana segmentacija maske neba iz 360° terenskih fotografij:** uporaba računalniškega vida za neposreden izračun realnega obzorja (sky-mask) in SVF iz hemisferičnih ali 360° fotografij na samem stojišču ter primerjava z modelom OSM + WorldCover + DEM.
