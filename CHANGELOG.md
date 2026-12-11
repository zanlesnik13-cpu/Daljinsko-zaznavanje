<!--
=============================================================================
NAVODILO ZA PRIHODNJE POSODOBITVE / FORMAT VNOSOV V CHANGELOG.md
Ob vsakem večjem razvojnem koraku ali commitu dodajte nov datiran razdelek
NA VRH te datoteke (takoj pod črto `---`) v naslednji predlogi:

## [YYYY-MM-DD] — Kratek opis mejnika

### Dodano (`Added`)
- ...

### Izboljšano (`Changed / Improved`)
- ...

### Popravljeno (`Fixed`)
- ...

### Prizadeti moduli (`Modules`)
- `modul1.py`, `modul2.py`
=============================================================================
-->

# Dnevnik sprememb (`CHANGELOG.md`)

Kronološki pregled razvoja geodetske spletne platforme **GeoSat Plan**, urejen po datumih (najnovejše spremembe na vrhu) po zgledu standarda *Keep a Changelog*.

---

## [2026-12-11] — Faza 4: Večtočkovno GNSS načrtovanje in 3D tahimetrična optična vidnost (Line-of-Sight)

### Dodano (`Added`)
- **Preklop načina v okolju 4 (`📍 Ena točka` vs. `📐 Več točk / Območje izmere (GNSS + tahimeter)`):** privzeti enotočkovni način ostaja 100 % nespremenjen, večtočkovni način pa omogoča določitev kandidatk na 3 načine: klikanje na zemljevid / risanje poligona z generatorjem mreže kandidatk (`4–9` točk, `generate_candidate_points_in_polygon`), urejanje tabele (`st.data_editor` v WGS84 ali D96/TM z višino instrumenta/prizme, privzeto `1,60 m`) oziroma lepljenje koordinat ter 1-klik 4-točkovni demo primer.
- **Večtočkovno GNSS in 3D tahimetrično jedro (`analyze_multipoint_gnss_and_los`, `compute_3d_tachymetry_los`):**
  - Ena skupna 3D mreža terena in ovir (`±300 m` obrobje okoli vseh točk, do `1500 × 1500 m`) za hitro hkratno vrednotenje vseh točk `T1..Tn` (`SVF [%]`, 24-urni `PDOP`/`HDOP`/`VDOP`, ocena `0–100`, tveganje večpotnosti, priporočena metoda).
  - Vektoriziran izračun 3D optične vidnosti (`Line-of-Sight`) na `2 m` koraku med vsemi pari `(Ti, Tj)` z upoštevanjem ukrivljenosti Zemlje in standardne optične refrakcije (`k = 0,13`), zaznavo najmanjšega odmika nad ovirami (`> 0,35 m`), razdalje in vrste ovire (`stavba` / `vegetacija` / `relief`) ter analizo povezanosti poligonske mreže in priporočil ekscentričnih GNSS navezav.
- **Interaktivna večtočkovna karta, matrika vidnosti in prenos v AI pomočnika (`build_multipoint_ai_summary`):** barvno kodirane oštevilčene oznake (`T1..Tn`), preklopni sloj `🔭 Tahimetrična vidnost (Line-of-Sight)` (polne zelene / črtkane rdeče vizure), razvrstitvena tabela stojišč, tabela vidnosti parov in gumb `🤖 Vprašaj AI Pomočnika o tej večtočkovni mreži`.

### Prizadeti moduli (`Modules`)
- `gnss_plan.py`, `app.py`, `i18n.py`, `README.md`, `CHANGELOG.md`

---

## [2026-12-11] — 3-stopenjska vsedržavna veriga slovenskih virov LiDAR/DMP (`evode.gov.si` → GURS WCS `DMP` → `gis.arso.gov.si`)

### Dodano (`Added`)
- **Stopnja 1 (`_try_fetch_evode_lidar_tiles`):** samodejno preverjanje in pretočni prenos 1×1 km `.laz` listov (`D96/TM`) z `evode.gov.si` (najprej novejši Cikel 2, nato Cikel 1) z vljudno glavo `User-Agent`, `timeout=(6, 30)` in takojšnjim čiščenjem začasnih `.laz` datotek v `/tmp`.
- **Stopnja 2 (`_try_fetch_gurs_wcs_ndsm`):** rastrski rezervni prenos izreza `700 × 700 m` (`±350 m`, `EPSG:3794`) digitalnega modela površja `DMP` (`SI.GURS.ZPDZ:DMP` / `DMP1`) prek javnega servisa **GURS WCS** (`ipi.eprostor.gov.si` / `prostor4.gov.si`), odštevanje `DMR` (WCS `DMR` ali morfološki teren) in tvorba `2 m` mreže `nDSM` (deluje tudi brez `lazrs`).

### Izboljšano (`Changed / Improved`)
- **Stopnja 3 (`gis.arso.gov.si`) in zgoščena diagnostika vseh 3 virov:** ohranjen obstoječi vzporedni prenos `.laz` listov z `gis.arso.gov.si` kot 3. poskus pred nemotenim preklopom na globalni model `OSM + Meta/WRI 1 m + WorldCover 10 m + Copernicus DEM`; ob nedosegljivosti vseh 3 strežnikov opozorilo izpiše natančen status vseh treh virov ter neposredno povezavo na novi portal GURS **CLSS 2023–2025** (`https://clss.si/`) za ročni prenos `nDMP.tif` ali `GKOT.laz`.

### Prizadeti moduli (`Modules`)
- `lidar_gurs.py`, `README.md`, `CHANGELOG.md`

---

## [2026-12-10] — Vljudno iskanje blokov ARSO LiDAR + sloj in status Meta/WRI Canopy Height (1 m)

### Dodano (`Added`)
- **Preklopni sloj `🌲 Višina krošenj (Meta/WRI 1 m)` v `LayerControl` (`gnss_plan.py`, `app.py`):** kadar Meta/WRI Global Canopy Height (1 m) vrne drevesne krošnje (`≥ 2 m`), se izriše prozoren zeleno-gradientni PNG sloj (`show=False` privzeto, znotraj zložljivega `LayerControl` v okolju 4), ki omogoča neposreden vizualni pregled krošenj in drevoredov nad podlago GURS DOF (0,25 m).
- **Ekspliciten status Meta/WRI (`fetch_meta_canopy_height_grid`):** funkcija zdaj vrača `(canopy_grid, meta_status_str)` (`"active (N px, max X.X m)"` ali natančen razlog `GEE nedostopen (...)`); napis modela ovir izpiše `Meta/WRI 1 m` izključno ob uspešnem prenosu, sicer pa jasno navede `(Meta/WRI GEE nedostopen)`.

### Izboljšano (`Changed / Improved`)
- **Vljudno sekvenčno iskanje blokov ARSO LiDAR (`_candidate_blocks_for_tile`, `_probe_arso_tile_head_uncached`):** namesto 28 vzporednih `HTTP HEAD` zahtevkov rezervno iskanje iz indeksa 21.268 listov izbere največ 1–3 najbližje kandidate blokov `b_XX` in jih preveri zaporedno z brskalniško glavo `User-Agent` ter takoj prekine ob `HTTP 403/429/503`.

### Popravljeno (`Fixed`)
- **Napaka projekcije pri `reduceResolution` v Google Earth Engine (`gee_engine.py`):** dodana prostorska omejitev `.filterBounds(region_4326)` in `.setDefaultProjection(ee.Projection("EPSG:3857").atScale(1))` na mozaiku `projects/meta-forest-monitoring-okw37/assets/CanopyHeight` pred `reduceResolution(ee.Reducer.max())`; začasne napake GEE se ne predpomnijo več 24 ur (`_MetaCanopyFetchFailed`).

### Prizadeti moduli (`Modules`)
- `lidar_gurs.py`, `gee_engine.py`, `gnss_plan.py`, `app.py`, `CHANGELOG.md`

---

## [2026-12-10] — Odprava tihega preklopa ARSO/GURS LiDAR + diagnostika in slovenski ortofoto GURS DOF (0,25 m)

### Dodano (`Added`)
- **Slovenski ortofoto GURS DOF (0,25 m) v vseh Leaflet zemljevidih (`add_gurs_dof_basemap`):** dodan uradni javni GURS WMS servis (`https://ipi.eprostor.gov.si/wms-si-gurs-dts/wms`, sloj `SI.GURS.ZPDZ:DOF025`, preverjen `HTTP 200 / image/jpeg`) kot izbirna podlaga **`🇸🇮 Ortofoto GURS (0,25 m)`** v zložljivem `LayerControl` vseh zemljevidov (okolja 1, 2, 3, 4 in 5), pri čemer globalna privzeta podlaga ostaja `Satelitska podlaga (Esri)`.
- **Eksplicitna diagnostika GURS/ARSO LiDAR (`lidar_status`, `lidar_diagnostic`):** modul `lidar_gurs.py` in `gnss_plan.py` zdaj vračata natančno stanje (`ok` / `partial` / `failed` / `outside_slovenia`) in jasen razlog napake (npr. `HTTP 503` / časovna omejitev / manjkajoč `lazrs`), okolje 4 (`GNSS planiranje`) pa prikaže zeleno značko aktivnih listov (`🏔️ GURS/ARSO LiDAR (2 m nDSM) aktiven — listi: TM_...`) ali kompaktno opozorilo z natančnim vzrokom namesto tihega preklopa na OSM.

### Izboljšano (`Changed / Improved`)
- **Zanesljivejši prenos ARSO LiDAR `.laz` (`_fetch_arso_lidar_tiles_uncached`):** standardna glava `User-Agent`, podaljšan časovni rok `timeout=(8, 45)`, 2 poskusa prenosa z zamikom `0,6 s`, predhodno preverjanje `laspy`/`lazrs` (`_check_laz_backend`) ter delno delovanje (`partial`) z uspešno prenesenimi listi, če odpove le robni list.

### Popravljeno (`Fixed`)
- **Neveljavno 24-urno predpomnjenje napak ARSO (`_fetch_arso_lidar_tiles_cached`):** začasne napake (npr. `HTTP 503` ali `timeout`) se ne shranjujejo več v `@st.cache_data(ttl=86400)` (preko interne izjeme `_ArsoLiDARFetchFailed`), zato ponoven poskus takoj znova preveri strežnik ARSO.

### Prizadeti moduli (`Modules`)
- `lidar_gurs.py`, `gnss_plan.py`, `map_overlay.py`, `app.py`, `i18n.py`, `README.md`, `CHANGELOG.md`

---

## [2026-12-10] — Popravek GURS/ARSO LiDAR: interpolacija DMR pod strehami, spajanje vseh 1×1 km listov in poligonska detekcija novogradenj

### Dodano (`Added`)
- **Poligonska detekcija novogradenj (`compute_lidar_dynamic_fusion`):** vsak tloris stavbe OSM se ocenjuje kot celoten poligon (1-piksel erodirana notranjost pri `≥ 9 px`, pogoj `≥ 50 %` prekrivanja z veljavno masko LiDAR `lidar_valid_mask`) z izračunom 85. percentila `lidar_nDSM`; stavba se označi kot oranžna `novogradnja` le, če je `p85 < 2.2 m`, kar odpravlja lažne alarme zaradi 1–2 m robnega zamika OSM ali območij brez podatkov.
- **Zaznava nevrisanih stavb v LiDAR-ju:** celice z `nDSM ≥ 3.0 m` in nizkim `NDVI < 0.25` se dodatno uvrstijo med trdne stavbne ovire (`obs_cls = 2`), tudi če stavba še ni vrisana v OSM.

### Izboljšano (`Changed / Improved`)
- **Vzporedni prenos in spajanje vseh presečnih 1×1 km listov ARSO LiDAR (`_fetch_arso_lidar_tiles_uncached`):** za celotno območje `±350 m` se samodejno razreši blok `b_XX` za vsak presečni list (`1`, `2` ali `4` listi, npr. `TM_503_112, TM_504_112, TM_503_111, TM_504_111`), prenese vzporedno prek `ThreadPoolExecutor(max_workers=4)` v začasno mapo in združi v eno brezšivno `2 m` mrežo brez navpičnih/vodoravnih odrezov na 1 km mejah `D96/TM`.
- **Prikaz vseh naloženih listov:** opis vira ovir v okolju 4 dinamično navaja vse spojene liste (`listi TM_...`).

### Popravljeno (`Fixed`)
- **Manjkajoče strehe stavb v `nDSM` (`process_lidar_pointcloud`):** uvedeno je maskiranje bitov klasifikacije LAS 1.2 (`cls & 0x1F`, da zastavice *Key-point / Synthetic / Overlap* ne izpustijo razredov 2 ali 6), vključitev vseh nešumnih površinskih razredov v `DMP` (`~isin(cls, [7, 18])`, vključno z razredom 1 in 6) z zapolnitvijo izoliranih 1-celičnih mikro-vrzeli znotraj `valid_cells_mask`, ter obvezna linearna interpolacija `DMR` pod tlorisi streh (`scipy.interpolate.griddata(..., method='linear')` + najbližji sosed za robove) **pred** odštevanjem `nDSM = DMP − DMR`.

### Prizadeti moduli (`Modules`)
- `lidar_gurs.py`, `gnss_plan.py`, `CHANGELOG.md`

---

## [2026-12-10] — Samodejni prenos GURS/ARSO LiDAR (`.laz`, D96/TM) na zahtevo za celotno Slovenijo

### Dodano (`Added`)
- **Samodejno odkrivanje blokov in prenos ARSO/GURS LiDAR (`fetch_arso_lidar_tiles`, `resolve_arso_lidar_tile_url`):** vključena je stisnjena referenčna tabela [`arso_lidar_blocks_d96.json.gz`](arso_lidar_blocks_d96.json.gz) za vseh **21.268 slovenskih 1×1 km listov D96/TM** (19 blokov `b_11–b_38`) s takojšnjo 0 ms razrešitvijo URL-ja `https://gis.arso.gov.si/lidar/gkot/laz/b_XX/D96TM/TM_{E}_{N}.laz` ter rezervnim vzporednim `HTTP HEAD` iskanjem.
- **Pretočni prenos `.laz` s takojšnjim čiščenjem `/tmp`:** pretočni prenos (`requests.get(..., stream=True)`) v `tempfile.TemporaryDirectory()`, eksplicitna dodelitev `EPSG:3794` (`D96/TM`, višine `SVS2000`), takojšen izrez na `±350 m` in `2 m` rasterizacija `DMR`/`DMP`/`nDSM`, pri čemer se v `@st.cache_data(ttl=86400, max_entries=12)` predpomnijo samo drobne `2 m` mreže, začasne `.laz` datoteke pa se takoj izbrišejo.
- **Stikalo v okolju 4 (`GNSS planiranje`):** **`🏔️ Samodejno naloži GURS/ARSO LiDAR (2 m nDSM) za Slovenijo`** (privzeto vklopljeno za točke v Sloveniji), prikaz oznake bloka `b_XX` in dinamična navedba lista `TM_...` v opisu vira ovir, z nemotenim preklopom na globalni model izven Slovenije ali ob začasni nedosegljivosti strežnika ARSO.

### Izboljšano (`Changed / Improved`)
- Ročni nalagalnik `.las`/`.laz`/`.tif` ostaja v zložljivi sekciji kot izbirni preglasitveni vir (npr. za lastne posnetke z dronom).

### Prizadeti moduli (`Modules`)
- `lidar_gurs.py`, `arso_lidar_blocks_d96.json.gz`, `gnss_plan.py`, `app.py`, `i18n.py`, `README.md`, `CHANGELOG.md`

---

## [2026-12-10] — GURS LiDAR (.las/.laz/GeoTIFF) 2 m DMR/DMP/nDSM in dinamična detekcija novogradenj ter posekov

### Dodano (`Added`)
- **Nov modul [`lidar_gurs.py`](lidar_gurs.py) + `laspy`/`lazrs`:** nativno branje oblakov točk **GURS / ARSO LiDAR** (`.las`, `.laz`) in GeoTIFF `nDSM` (`.tif`) z izrezom `±350 m` okoli GNSS stojišča ter hitro `2 m` rasterizacijo **DMR** (ASPRS razred 2, 10. percentil z interpolacijo pod stavbami), **DMP** (95. percentil brez šuma 7/18), **nDSM** (`DMP − DMR`), razreda **6 (Stavbe)** in razredov **3–5 (Vegetacija)**.
- **D96/TM 1×1 km lokator listov GURS (`get_gurs_lidar_tile_info`):** samodejni izračun uradne oznake lista `TM_{E//1000}_{N//1000}` (ter sosednjih listov ob robu) z neposrednimi povezavami na portala ARSO LiDAR in eProstor ter neblokirajočo poizvedbo (`try_autofetch_arso_lidar_tile`).
- **Dinamična fuzija LiDAR + ažurni OSM + Sentinel-2 (`compute_lidar_dynamic_fusion`):**
  - Zaznava **novogradenj** (`new_building_mask`), kjer ima ažurni tloris stavbe OSM na starejšem LiDAR-ju `nDSM < 2.2 m`, ter samodejno vstavljanje višine stavbe OSM v 3D model ovir.
  - Zaznava **nedavnih posekov dreves** (`cleared_canopy_mask`, kjer ima LiDAR vegetacija `≥ 3 m` na zadnjem Sentinel-2 `NDVI < 0.22` oz. `< 0.12` pozimi) in **verjetno porušenih objektov** (`NDVI > 0.45` brez stavbe OSM) z znižanjem višine na `0 m`.
- **Sloj `🟠 Zaznane spremembe (novogradnje / poseki)`** v Leaflet `LayerControl`, zložljiva sekcija **GURS LiDAR** v okolju 4 (**GNSS planiranje**), 3-kartični KPI povzetek in gumb **Vprašaj AI Pomočnika o tej GNSS točki** s prenosom konteksta LiDAR/sprememb.

### Izboljšano (`Changed / Improved`)
- 72-sektorska žarkovna analiza in 16-smerni izračun Open-Sky SVF v `gnss_plan.py` podpirata natančen `2 m` korak neposredno na združeni mreži GURS LiDAR + OSM/S2 ter uporabljata `2 m` LiDAR DMR za višino stojišča.
- Zaščita JS skripte za nalaganje slik v `app.py`, da nikoli ne prepiše atributa `accept` za `.las`/`.laz`/`.tif` nalagalnike.

### Prizadeti moduli (`Modules`)
- `lidar_gurs.py`, `gnss_plan.py`, `app.py`, `i18n.py`, `requirements.txt`, `README.md`, `CHANGELOG.md`

---

## [2026-12-10] — Preimenovanje v GeoSat Plan, 3D OSM drevesa + Meta/WRI 1 m Canopy in dinamična detekcija sprememb

### Dodano (`Added`)
- **Preimenovanje aplikacije v `GeoSat Plan`** v naslovu brskalnika (`st.set_page_config`), glavnem naslovu vmesnika (`SL`/`EN`), AI pomočniku, tehnični nogi tiskalnih kart (`kartografija.py`) in dokumentaciji (`README.md`).
- **OSM posamezna drevesa in drevoredi v GNSS planiranju:** razširjena enojna poizvedba Overpass (`_fetch_osm_obstacles`) z `node["natural"="tree"]` (privzeto `9.5 m`, krog `3.5 m`) in `way["natural"="tree_row"]` (privzeto `11.0 m`, pas `4 m`) na `5 m` mreži (`_rasterize_osm_trees_5m`).
- **Meta / WRI Global Canopy Height (1 m) preko Google Earth Engine:** nov predpomnjeni pomočnik `fetch_meta_canopy_height_grid` v `gee_engine.py` (`projects/meta-forest-monitoring-okw37/assets/CanopyHeight`, max-redukcija na `5 m` mrežo, filter `< 2.0 m → 0 m`, omejitev `2–45 m`, varna časovna omejitev `8 s`).
- **Dinamična detekcija sprememb (`compute_dynamic_change_detection`):** navzkrižna preverba statičnih krošenj in OSM stavb proti zadnjemu jasnemu **Sentinel-2 L2A** (`NDVI` in `NDBI`) — zaznava verjetnega nedavnega poseka (`cleared_canopy_mask` z dinamičnim znižanjem višine krošenj na `0 m`) in možnih novogradenj izven OSM (`new_building_mask`), z oznako opozorila v okolju 4 in kontekstu AI pomočnika.

### Izboljšano (`Changed / Improved`)
- Združevanje virov krošenj v `classify_surface_obstruction_heights` z `np.maximum.reduce([meta_canopy_grid, osm_tree_grid, worldcover_tree_grid])` ter dinamični opis aktivnih virov modela ovir v okolju **GNSS planiranje** in kartici AI pomočnika.

### Popravljeno (`Fixed`)
- Preprečevanje lažnih ovir krošenj na območjih nedavnega poseka ter ohranjena polna odprtost stadionov, cest in trgov (`SVF ≥ 75 %`).

### Prizadeti moduli (`Modules`)
- `app.py`, `i18n.py`, `kartografija.py`, `gnss_plan.py`, `gee_engine.py`, `ai_pomocnik.py`, `README.md`, `CHANGELOG.md`

---

## [2026-12-10] — Dokumentacija za akademski pregled, stabilnost AI odgovorov in terenska validacija

### Dodano (`Added`)
- Celovita akademska dokumentacija v `README.md` s pregledno tabelo vseh virov podatkov in API-jev, metodologijo 5 delovnih okolij ter strukturiran kronološki `CHANGELOG.md`.
- Neposreden 1-klik prehod iz kartice terenske validacije (*Ground-Truthing*) v delovno okolje **GNSS planiranje** s samodejnim prenosom koordinat.
- Legenda razredov **ESA WorldCover 10 m** v kartici terenske validacije.

### Izboljšano (`Changed / Improved`)
- Povečana omejitev izhodnih žetonov (`maxOutputTokens = 8192`) in omejen `thinking_budget` za model `gemini-4-hydrogen` s samodejnim zaznavanjem predčasnega odreza (`MAX_TOKENS`) in dopolnitvenim preklopom na `gemini-3.8-flash`.
- Prioritizacija `gemini-4-hydrogen` pri preklopu na plačljivi ključ API, sinhronizirana oznaka aktivnega modela ter ohranitev naložene fotografije ob ponovnem poskusu (*Ponovi*).
- Postavitev zemljevida in gumba za skok v GNSS na vrh kartice terenske validacije ter izostritev prekrivala Sentinel-2 RGB.

### Popravljeno (`Fixed`)
- Prijava uporabnikov: preprečeno zaklepanje zaradi samodejne velike začetnice gesla na mobilnih napravah in dodana 30-dnevna obstojnost seje ob osvežitvi strani.
- Nalaganje fotografij na tablicah (Samsung Gallery / My Files): prilagojen `accept=*/*` za ohranitev metapodatkov EXIF GPS.
- Odstranjene surove oznake `<br>` in `None` v tabeli terenske validacije ter dodan samodejni ponovni poskus ob napaki GitHub HTTP 500 pri sinhronizaciji.

### Prizadeti moduli (`Modules`)
- `README.md`, `CHANGELOG.md`, `ai_pomocnik.py`, `app.py`, `auth.py`, `github_sync.py`

---

## [2026-12-09] — Polna podpora HEIC/HEIF in natančno luščenje EXIF GPS/kompasa

### Dodano (`Added`)
- Polna podpora za fotografije v formatu **HEIC/HEIF** preko knjižnice `pillow-heif` s samodejno pretvorbo v orientiran JPEG za predogled in analizo v modelu Gemini.

### Popravljeno (`Fixed`)
- Natančno branje pod-IFD za GPS (`0x8825`) in azimuta kompasa iz metapodatkov **EXIF/XMP** v fotografijah HEIF/JPEG s samodejno sinhronizacijo smeri kamere v AI pomočniku.
- Prilagojen atribut nalaganja slik (`image/*`) za neposredno odpiranje galerije na Android/iOS napravah.

### Prizadeti moduli (`Modules`)
- `ai_pomocnik.py`, `app.py`, `requirements.txt`

---

## [2026-12-08] — Avtomatska terenska validacija (EXIF Ground-Truthing) v AI pomočniku

### Dodano (`Added`)
- Samodejno luščenje koordinat GPS, azimuta kompasa, nadmorske višine in časa iz terenskih fotografij v AI pomočniku s samodejno satelitsko terensko validacijo (*in-situ Ground-Truthing*: Sentinel-2, ESA WorldCover, Copernicus DEM).

### Prizadeti moduli (`Modules`)
- `ai_pomocnik.py`, `app.py`, `geodezija_crs.py`

---

## [2026-12-07] — 3D stavbe iz OSM za GNSS, MODIS 11A2 LST, globalno iskanje krajev in skupni RGB razteg

### Dodano (`Added`)
- Globalno iskanje krajev s sprotno dopolnitvijo (*type-ahead autocomplete*) preko `streamlit-searchbox` in **Photon API** (s prednostjo za večja mesta in Slovenijo).
- Razširitev logaritemskega drsnika radija AOI do **500 km** in **1000 km** za velika regionalna območja.

### Izboljšano (`Changed / Improved`)
- Zamenjava vrstic gumbov z čistimi spustnimi seznami pri spektralnih indeksih in brezoblačnem mozaiku ter preureditev kontrol v **Kartografiji** v 4 kompaktne zavihke s fiksnim živim predogledom.
- Privzeto skrčenje nadzorne plošče slojev (`LayerControl`) na vseh Leaflet zemljevidih.

### Popravljeno (`Fixed`)
- **GNSS 3D model ovir:** zamenjava razreda 50 (WorldCover) z dejanskimi tlorisi in višinami stavb iz **OpenStreetMap Overpass API** na **5 m** mreži (z 10 m vplivnim pasom), zato stadioni, ceste in trgi pravilno izkazujejo odprto nebo.
- **MODIS 11A2 LST:** popravljeno nalaganje in skaliranje termalnega kanala (`DN × 0.02 − 273.15 [°C]`).
- **Zimski Sentinel-2 RGB:** odpravljen barvni odtenek s skupnim oblačno robustnim raztegom odbojnosti (*joint reflectance stretch*).
- **Interaktivni zemljevidi:** odstranjeno utripanje in vračanje povečave (`zoom snap-back`) z uporabo posodobitev `feature_group_to_add`.

### Prizadeti moduli (`Modules`)
- `gnss_plan.py`, `stac_loader.py`, `analize.py`, `map_overlay.py`, `kartografija.py`, `app.py`, `requirements.txt`

---

## [2026-12-06] — Nadgradnja tiskalne kartografije in ergonomija izbire AOI

### Dodano (`Added`)
- Stopničasti logaritemski drsnik radija AOI, prehodni (*click-through*) sloji na zemljevidih AOI/GNSS ter poudarjene aktivne časovne prednastavitve.

### Popravljeno (`Fixed`)
- Samodejni izris živega predogleda tiskalne karte ob odprtju okolja **Kartografija** in zanesljivo ročno X/Y pozicioniranje elementov na tablicah.

### Prizadeti moduli (`Modules`)
- `kartografija.py`, `app.py`, `map_overlay.py`

---

## [2026-12-05] — Poenotenje AI pomočnika z delovnimi okolji 1–4, 4–5× pohitritev AI in QGIS-stil Kartografije

### Dodano (`Added`)
- **Kartografija:** prosti X/Y urejevalnik postavitve po zgledu QGIS, 6 oznak severa, nalaganje lastnih simbolov z odstranitvijo ozadja, podpora za sloje GEE in AI pomoč pri oblikovanju karte.
- **Časovne vrste:** nadgradnja primerjave datumov $t_1 / t_2$ s takojšnjim predpomnjenim preklopom med RGB in indeksi ter neposrednim prenosom točnega aktivnega sloja v Kartografijo.
- **GNSS Open-Sky zemljevid:** tekoča animacija gibanja satelitov (*Play/Pause*) na odjemalski strani.
- Poenotenje vseh kart, GEE mozaikov, animiranih GNSS Open-Sky slojev ($\pm 1.4\text{ km}$), IERS EOM 150 s in 300 DPI predogledov med AI pomočnikom in delovnimi okolji 1–4.

### Izboljšano (`Changed / Improved`)
- **4–5× hitrejši AI pomočnik:** vzporedno nalaganje epoh, omejitev na 8–10 epoh, dinamično skaliranje ločljivosti, hiter preklop ob napaki 429 in leno ustvarjanje GIF.
- Dodan povzetek *TL;DR* in zavijanje zavihkov AI kart v `@st.fragment` za odpravo skakanja strani.

### Popravljeno (`Fixed`)
- Odpravljena neskončna zanka ponovnega zagona pri stikalu GEE v okolju 2, napaka `StreamlitWidgetAlreadyInstantiatedError` pri drsniku AOI, zamujeni prvi klik gumba za izračun GNSS ter pretemen razteg Landsat RGB.
- Prednostna raba latiničnih imen krajev za preprečevanje manjkajočih znakov (*tofu*) v tiskalni kartografiji.

### Prizadeti moduli (`Modules`)
- `ai_pomocnik.py`, `kartografija.py`, `gnss_plan.py`, `gee_engine.py`, `casovne_vrste.py`, `map_overlay.py`, `app.py`

---

## [2026-12-04] — Razširjeni kontekstni sloji za GNSS (±1.4 km) in IERS EOM 150 s

### Dodano (`Added`)
- Podpora za časovni korak **150 s** pri prenosu matrike orientacije Zemlje **IERS EOM (`ITRF → ICRF`)**.
- Sloji **Copernicus DEM**, **ESA WorldCover 10 m** in **Sentinel-2 NDVI** na GNSS zemljevidu, razširjeni na enotno območje **$\pm 1.4\text{ km}$**.

### Popravljeno (`Fixed`)
- Ohranitev točnih koordinat GNSS stojišča v AI pomočniku brez odmika zaradi geokodiranja, prilagojena predloga terenskih ukrepov ter poravnava 5-kartične vrstice KPI.

### Prizadeti moduli (`Modules`)
- `gnss_ephemerides.py`, `gnss_plan.py`, `ai_pomocnik.py`, `app.py`

---

## [2026-12-03] — Združitev v 5 delovnih okolij, prenova vmesnika in GEE za velika območja

### Dodano (`Added`)
- Brezšivna vizualizacija velikih območij (> 250 km²) za **Sentinel-2**, **Landsat** in **Sentinel-1** ter spektralne indekse in brezoblačne mozaike preko strežniških ploščic **Google Earth Engine**.
- Zložljiv sinhroniziran izbirnik AOI v delovnem okolju **2. Časovne vrste in nesreče**.

### Izboljšano (`Changed / Improved`)
- **Preoblikovanje arhitekture v 5 logičnih delovnih okolij** (združitev prvotnih okolij 1 in 2 v enotno okolje **1. Posnetki, analize in relief**).
- Celostna grafična prenova uporabniškega vmesnika (svetla kartografska barvna shema, tipografija *IBM Plex Sans* s `tabular-nums`, odprava nepotrebnega gnezdenja kartic in uporaba `@st.fragment` proti skakanju strani).
- Takojšnje odpiranje okolja **GNSS planiranje** brez blokirajočih omrežnih klicev in sproten prikaz korakov izračuna.

### Popravljeno (`Fixed`)
- Popravljeni podpisi funkcij `progress_cb` v `gee_engine.py`, `NameError` v GEE mozaiku, varna rezerva histograma indeksov, ponovno centriranje ob iskanju kraja ter osvežitev tedna GPS / DOY.

### Prizadeti moduli (`Modules`)
- `app.py`, `gee_engine.py`, `gnss_plan.py`, `kartografija.py`, `analize.py`, `i18n.py`

---

## [2026-12-02] — IERS EOM (ITRF → ICRF), kalibracija GNSS ovir in revizija celotne kode

### Dodano (`Added`)
- Prenosnik matrik in kvaternionov orientacije Zemlje **IERS Earth Orientation Matrix (`ITRF → ICRF`)** iz pariškega observatorija (`hpiers.obspm.fr`) ter izbira enodnevnega ali večdnevnega načina prenosa efemerid.

### Izboljšano (`Changed / Improved`)
- **GNSS 24-urni graf DOP:** samodejna logaritemska skala z dinamičnim razponom do `1000` (brez odreza pri `y = 100`) in senčenjem intervalov z manj kot 4 sateliti.
- **GNSS analiza ovir:** vektorsko senčenje horizonta za karto odprtega neba, začetek bližnjega žarkovnega sledenja pri `10 m`, umerjanje ocene večpotja (*multipath*) in kakovosti točke.
- Onemogočeno nenamerno povečevanje grafov Plotly na dotik po celotni aplikaciji.

### Popravljeno (`Fixed`)
- Obsežna revizija kode po vseh modulih (podpisi funkcij, i18n ključi, omejitve datumov, JSON serializacija, robni numerični primeri).
- Prednostna razrešitev `GFZ0OPSFIN` na zrcalih pred rezervno `MGEX RAP`, posodobljen razčlenjevalnik **NOAA Kp JSON** in popravljeno nalaganje **ESA WorldCover 10 m** iz STAC.

### Prizadeti moduli (`Modules`)
- `gnss_ephemerides.py`, `gnss_plan.py`, `ai_pomocnik.py`, `app.py`, `i18n.py`

---

## [2026-12-01] — Prenos uradnih GNSS produktov, SLO_VRP2016/Koper, GPT3 in dvojni ključ Gemini

### Dodano (`Added`)
- Nov modul **`gnss_ephemerides.py`** za večdnevni prenos uradnih GNSS produktov (**CODE**, **ESOC**, **IGS**, **GFZ**, **BKG/CDDIS/SOPAC/WHU**): `BRDC` (RINEX v2/v3), `SP3` (`ULT`/`RAP`/`FIN`), `CLK`, `ERP`, `DCB/OSB` (`BIA`), `IONEX`, `ANTEX` (`igs20.atx`, `NGS ANTCAL`).
- Neposreden prenos slovenskega državnega kvazigeoida **`SLO_VRP2016/Koper`** (`GEM`, `GRD/GRI`, `XYZ`), troposferskega modela **`GPT3`** in 1-klik geodetske predloge z izvozom v ZIP.
- Integracija prenosa GNSS efemerid in *zero-LLM* ponovnega prikaza v AI pomočnik.
- Prednostna veriga modelov **Gemini 4 Hydrogen → 3.8 Flash → 3.6 Flash** s samodejnim preklopom med brezplačnim in plačljivim ključem API.

### Izboljšano (`Changed / Improved`)
- Integracija **ESA WorldCover 10 m** v GNSS planiranje (preprečitev zamenjave travnikov za gozd), visokokontrastna barvna shema za karto odprtega neba in razširitev konteksta Sentinel-2 RGB na `±1400 m`.

### Popravljeno (`Fixed`)
- Odstranjeno zrcalo `igs.ign.fr`, dodano predpomnjenje tedenskih seznamov na zrcalih BKG/IGS/WHU/SOPAC, pravilno ujemanje tedenskih nedeljskih datotek `ERP` (`07D`) ter poenotena matematika SVF/zakritja in oznaka NOAA Kp.

### Prizadeti moduli (`Modules`)
- `gnss_ephemerides.py`, `gnss_plan.py`, `ai_pomocnik.py`, `app.py`

---

## [2026-11-30] — Namensko delovno okolje GNSS planiranje s pravimi tirnicami SGP4

### Dodano (`Added`)
- Samostojno delovno okolje **GNSS planiranje** z neposrednim izborom točke na zemljevidu, večsistemskim vnosom koordinat (**D96/TM**, **D48/GK**, **WGS84**, **UTM**) in pravimi 4-konstelacijskimi tirnicami **CelesTrak SGP4** (`GPS`, `GLONASS`, `Galileo`, `BeiDou`).
- Karta odprtega neba na satelitski podlagi, združena maska ovir DEM + Sentinel-2, animiran 4-konstelacijski Skyplot s časovnim drsnikom, iskalnik optimalnega časovnega okna, indeks **NOAA Kp** in izvoz terenskega načrta.
- Integracija 4-konstelacijskega GNSS planiranja in vizualne analize terenskih fotografij ovir v AI pomočnik.

### Popravljeno (`Fixed`)
- Poenotena matematika KPI/tabel sprememb $\Delta$ v AI pomočniku in odzivnost KPI kartic na tablicah.

### Prizadeti moduli (`Modules`)
- `gnss_plan.py`, `geodezija_crs.py`, `ai_pomocnik.py`, `app.py`

---

## [2026-11-26] — Google Earth Engine (GEE), MODIS, polarni CRS in Zero-LLM Replay

### Dodano (`Added`)
- Nov modul **`gee_engine.py`** za strežniško obdelavo celinskih in večdesetletnih analiz preko **Google Earth Engine** s samodejno inicializacijo iz `st.secrets`.
- Celinski in polarni način s senzorjem **MODIS** (`modis-09A1-061` 500 m, `modis-11A2-061` 1 km) ter polarnima stereografskima projekcijama (**`EPSG:3413`** za Arktiko in **`EPSG:3031`** za Antarktiko).
- 1-klik gumb ***Zero-LLM Visual Replay*** za takojšnjo ponovno vizualizacijo kart, $\Delta$ sprememb in Timelapse za shranjene AI pogovore brez ponovnega klica LLM.
- Ročno izločanje posameznih sličic in filtriranje po senzorjih v vizualnem **Timelapse**.

### Izboljšano (`Changed / Improved`)
- Pohitritev analiz GEE z združenimi statističnimi klici, 4-nitnimi predogledi, dvostopenjskim brezvrzelim medianim mozaikom in samodejnim rezervnim preklopom na STAC.

### Popravljeno (`Fixed`)
- Reprojekcija prekrival Leaflet v `EPSG:3857` za natančno poravnavo na polarnih območjih, normalizacija `start_datetime` za 8-dnevne mozaike MODIS in varno čiščenje `GEE_PROJECT_ID`.

### Prizadeti moduli (`Modules`)
- `gee_engine.py`, `stac_loader.py`, `geodezija_crs.py`, `map_overlay.py`, `ai_pomocnik.py`, `casovne_vrste.py`, `app.py`

---

## [2026-11-25] — Večsenzorska fuzija, 6 novih indeksov, uporabniški računi in GitHub sinhronizacija

### Dodano (`Added`)
- Novi moduli **`auth.py`**, **`projekti.py`** in **`github_sync.py`** za uporabniško prijavo, shranjevanje projektov, kartografskih predlog, več pogovornih niti v AI pomočniku (preimenovanje, pripenjanje, brisanje, urejanje) ter samodejno oblačno sinhronizacijo na GitHub.
- 6 dodatnih spektralnih indeksov z informativnimi karticami (**EVI**, **SAVI**, **NDMI**, **NDRE**, **BSI**, **BAI**) ter večsenzorska fuzija (**Landsat + Sentinel-2**, **SAR + Optika**, **Optika + Termalno**).
- Zaznava novonastalih proglacialnih jezer preko $\Delta\text{NDWI}$ in vodno korigiranega $\Delta\text{NDSI}$ ter ločitev pred-1990 vizualnega arhiva od radiometrično zanesljive osnove ($\ge 1990$).
- Interaktivni drsnik $t_1 / t_2$, karta sprememb $\Delta$ in vizualni Timelapse GIF neposredno v pogovoru AI pomočnika.

### Popravljeno (`Fixed`)
- Odpravljeni črni šivi med ploščicami Sentinel-2 z mozaikiranjem ob upoštevanju `nodata` in prosojnega kanala alfa, popravljena poravnava metričnih rastrov in delovanje kolesca miške na Leaflet zemljevidih.

### Prizadeti moduli (`Modules`)
- `auth.py`, `projekti.py`, `github_sync.py`, `analize.py`, `stac_loader.py`, `casovne_vrste.py`, `ai_pomocnik.py`, `map_overlay.py`, `app.py`

---

## [2026-11-24] — QGIS-stil kartografskega urejevalnika in pogovorni AI agent

### Dodano (`Added`)
- Nadgradnja **`kartografija.py`** v urejevalnik tiskalnih kart po zgledu QGIS (`MapLayoutConfig`, pozicioniranje elementov, vstavna pregledna karta, slogi koordinatne mreže, 300 DPI PDF/PNG) s povezavo iz AI pomočnika.
- Nadgradnja **`ai_pomocnik.py`** v celovit pogovorni agent Gemini s podporo pojasnjevalnemu načinu in preklopnim satelitskim slojem.

### Popravljeno (`Fixed`)
- Preoblikovan drsnik **Prej / Potem** kot samostojna komponenta Leaflet 1.9.4 z zanesljivim obrezovanjem slojev in podporo za dotik.

### Prizadeti moduli (`Modules`)
- `kartografija.py`, `ai_pomocnik.py`, `map_overlay.py`, `app.py`

---

## [2026-11-22 – 2026-11-23] — Relief (Copernicus DEM 30 m), LST, NDSI in globalni auto-UTM

### Dodano (`Added`)
- Nov modul **`relief.py`**: analiza reliefa iz **Copernicus DEM GLO-30** (naklon, ekspozicija, senčeni relief, vzdolžni profil **A → B**) in merilno orodje na zemljevidu.
- Temperatura površja **Landsat LST [°C]**, spremljanje snega in ledenikov (**NDSI** z določitvijo snežne meje iz DEM) ter samodejni globalni **WGS 84 / UTM** (`EPSG:326xx` / `327xx`).
- Konfiguracija `.devcontainer/devcontainer.json` za GitHub Codespaces ter 4-nitno vzporedno nalaganje časovnih vrst.

### Popravljeno (`Fixed`)
- Izločanje pasov **Landsat 7 SLC-off**, čiščenje napak Landsat 5 in nadgradnja primerjalnika za 2–3 datume.

### Prizadeti moduli (`Modules`)
- `relief.py`, `geodezija_crs.py`, `stac_loader.py`, `analize.py`, `casovne_vrste.py`, `app.py`, `.devcontainer/devcontainer.json`

---

## [2026-11-21] — Faze 1–5: Slippy zemljevid, kartografija, nesreče, AI pomočnik in GNSS

### Dodano (`Added`)
- **Faza 1 (`map_overlay.py`):** interaktivni satelitski slippy-map prikazovalnik z nadzorom prosojnosti in preklapljanjem slojev.
- **Faza 2 (`kartografija.py`):** geodetski kartografski izvoz z mrežo D96/TM, merilom, oznako severa in legendo (300 DPI PDF/PNG).
- **Faza 3 (`nesrece.py`):** hitra ocena naravnih nesreč (poplave SAR, požari `dNBR`, vetrolom $\Delta\text{NDVI}$) s slovenskimi študijskimi primeri.
- **Faza 4 (`ai_pomocnik.py`):** vgrajeni AI pomočnik (Gemini API + lokalni razčlenjevalnik) s prenosom v Kartografijo.
- **Faza 5 (`gnss_plan.py`):** prva različica modula za GNSS načrtovanje (Skyplot, DOP, maska ovir DEM + Sentinel-2).

### Popravljeno (`Fixed`)
- Odklenjen zgodovinski izbirnik datumov od leta **1984** dalje, filtriranje 90 % pokritosti pasu AOI in časovno vzorčenje.

### Prizadeti moduli (`Modules`)
- `map_overlay.py`, `kartografija.py`, `nesrece.py`, `ai_pomocnik.py`, `gnss_plan.py`, `stac_loader.py`, `app.py`

---

## [2026-11-18 – 2026-11-20] — Začetek projekta in večsenzorsko jedro (Sentinel-2, Landsat, Sentinel-1)

### Dodano (`Added`)
- Začetna zasnova platforme (`app.py`, `geodezija_crs.py`, `stac_loader.py`, `analize.py`, `casovne_vrste.py`, `i18n.py`) z dvojezičnim vmesnikom (`SL`/`EN`) in sistemom **D96/TM (`EPSG:3794`)**.
- Podpora za **Sentinel-2 L2A**, **Landsat C2 L2 (1984–danes)** in **Sentinel-1 SAR RTC** preko Microsoft Planetary Computer STAC API, interaktivno risanje poligonov (`rio.clip`) in izvoz GeoTIFF.
- Vizualni **Timelapse GIF**, primerjava Prej/Potem, spektralni podpis točke, hitra 4-razredna raba tal, brezoblačni mediani mozaik ter geokodiranje krajev (**Photon** + **Nominatim**).

### Prizadeti moduli (`Modules`)
- `app.py`, `geodezija_crs.py`, `stac_loader.py`, `analize.py`, `casovne_vrste.py`, `i18n.py`, `test_step1.py`
