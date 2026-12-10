# BiElast-CTS → nnU-Net alapmodell

Feladat: a nervus medianus szegmentálása B-mód képen (1 csatorna, 1 előtércímke).
Az elasztogram nem bemenet: a merevséget a kész maszkon belül olvassuk ki belőle.

## Mi van a mappában

| Útvonal | Tartalom |
|---|---|
| `Final/` | az eredeti Zenodo-adat, érintetlenül |
| `scripts/prepare_nnunet_dataset.py` | az átalakító szkript (fix seed, újrafuttatható) |
| `nnUNet_raw/Dataset501_BiElastCTS/imagesTr`, `labelsTr` | 120 tanítóeset (`ctrl_001_0000.png` / `ctrl_001.png`) |
| `nnUNet_raw/Dataset501_BiElastCTS/imagesTs`, `labelsTs` | 27 érintetlen teszteset |
| `.../dataset.json` | csatorna, címkék, fájlvégződés |
| `.../splits_final.json` | 5 fold a 120 eseten (96 tanító + 24 validáció) |
| `.../cases.csv` | esetenként: csoport, NCS, CSA, SWE, maszkterület pixelben, fold |

## Hogyan készült a felosztás

- Teszt (27) és foldok: csoport × NCS-fokozat szerint rétegezve.
- Nincs betegazonosító, ezért az egymást követő sorszámú, pontosan azonos méretű képek
  egy csoportként mozognak (97 csoport, a legnagyobb 6 kép). Ez csak óvatossági heurisztika.
- Maszkok: 0/255 → 0/1; két maszkból (ctrl_034, ctrl_042) 1–2 kósza pixel törölve.
- A tesztkészlethez a végső kiértékelésig ne nyúljunk.

## Augmentáció

Nem kell előre forgatott/tükrözött másolatokat gyártani: az nnU-Net tanítás közben maga
augmentál (forgatás, skálázás, tükrözés, intenzitás). Az előre legyártott másolatok ráadásul
átszivároghatnának a tanító- és a validációs oldal között.

## Futtatás a GPU-s gépen

A teljes `nnUNet_raw` mappát kell átmásolni.

```bash
# 1) környezet (Python >= 3.10; előbb a géphez illő PyTorch, utána:)
pip install nnunetv2
export nnUNet_raw=/ut/nnUNet_raw
export nnUNet_preprocessed=/ut/nnUNet_preprocessed
export nnUNet_results=/ut/nnUNet_results

# 2) tervezés + előfeldolgozás (ez ellenőrzi is az adathalmazt)
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity

# 3) a saját felosztásunk bemásolása (enélkül véletlen foldokat csinál)
cp $nnUNet_raw/Dataset501_BiElastCTS/splits_final.json $nnUNet_preprocessed/Dataset501_BiElastCTS/

# 4) tanítás, 5 fold
for f in 0 1 2 3 4; do nnUNetv2_train 501 2d $f --npz; done

# 5) jóslás a tesztkészletre (alapból az 5 fold együttese)
nnUNetv2_predict -i $nnUNet_raw/Dataset501_BiElastCTS/imagesTs -o preds_test -d 501 -c 2d
```

Próbafutás MacBookon, csak annak ellenőrzésére, hogy a folyamat végigmegy
(a rövid tanító neve verziónként eltérhet, `nnUNetv2_train -h` megmutatja):

```bash
nnUNetv2_train 501 2d 0 -device mps -tr nnUNetTrainer_5epochs
```

## Mit mérünk a végén

1. Dice a radiológus maszkjához képest (a keresztvalidáció foldonként kiírja:
   `nnUNet_results/.../fold_X/validation/summary.json`).
2. CSA-egyezés: jósolt maszkterület (pixel) × `mm2_per_px_from_csa` a `cases.csv`-ből,
   összevetve a táblázat CSA-értékével (Bland–Altman, átlagos abszolút eltérés).
   A képekhez nincs pixelméret, ezért a skálát a radiológus saját maszkjából és CSA-jából
   számoltuk vissza; ez az adathalmazon belüli összevetésre jó, saját felvételeknél a
   készülék skáláját kell használni.

Állapot: az adathalmaz szerkezete és a felosztás ellenőrizve; az nnU-Net saját
integritás-ellenőrzése (2. lépés) még nem futott rajta.
