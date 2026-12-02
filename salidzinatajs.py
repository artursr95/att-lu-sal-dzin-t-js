import os
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter, laplace
from skimage.metrics import structural_similarity


# 1. ATTĒLU IELĀDE

# Ievada trīs viena un tā paša fotoattēla versiju failu ceļus.
cels_ori = input("Oriģinālā attēla ceļš: ").strip().strip('"')
cels_mi = input("ChatGPT apstrādātā attēla ceļš: ").strip().strip('"')
cels_man = input("Manuāli apstrādātā attēla ceļš: ").strip().strip('"')

try:
    # Ņem vērā attēlu orientāciju un pārveido tos RGB krāsu telpā.
    ori = ImageOps.exif_transpose(Image.open(cels_ori)).convert("RGB")
    mi = ImageOps.exif_transpose(Image.open(cels_mi)).convert("RGB")
    man = ImageOps.exif_transpose(Image.open(cels_man)).convert("RGB")
except OSError:
    print("Kļūda: neizdevās atvērt kādu no attēliem.")
    raise SystemExit(1)


# 2. SĀKOTNĒJO TEHNISKO PARAMETRU IEGŪŠANA

# Saglabā izšķirtspēju pirms attēlu samazināšanas.
izsk_ori = f"{ori.width} x {ori.height}"
izsk_mi = f"{mi.width} x {mi.height}"
izsk_man = f"{man.width} x {man.height}"

# Faila izmēru baitos dala ar 1000, iegūstot KB.
izm_ori = os.path.getsize(cels_ori) / 1000
izm_mi = os.path.getsize(cels_mi) / 1000
izm_man = os.path.getsize(cels_man) / 1000


# 3. ORIĢINĀLĀ ATTĒLA VIZUĀLO PARAMETRU APRĒĶINĀŠANA

# Viena funkcija aprēķina tos pašus rādītājus katram attēlam.
def vizualie_parametri(attels):
    # Pārveido funkcijai nodoto attēlu pelēktoņos.
    peleks = np.array(attels.convert("L"), dtype=np.float64)

    # Spilgtums: pikseļu intensitāšu summa dalīta ar to skaitu.
    spilgtums = np.sum(peleks) / peleks.size

    # Kontrasts: pikseļu spilgtuma standartnovirze.
    kontrasts = np.sqrt(np.mean((peleks - spilgtums) ** 2))

    # Piesātinājums: HSV S kanāla vidējā vērtība procentos.
    hsv = np.array(attels.convert("HSV"))
    piesatinajums = np.mean(hsv[:, :, 1]) / 255 * 100

    # Asums: Laplasa filtra rezultāta dispersija.
    laplasa_attels = laplace(peleks)
    asums = np.mean((laplasa_attels - np.mean(laplasa_attels)) ** 2)

    # Trokšņa novērtējums: izpludina attēlu ar 3 x 3 filtru,
    # atņem izpludināto attēlu un aprēķina starpības standartnovirzi.
    izpludinats = uniform_filter(peleks, size=3)
    starpiba = peleks - izpludinats
    troksnis = np.sqrt(np.mean((starpiba - np.mean(starpiba)) ** 2))

    return spilgtums, kontrasts, piesatinajums, asums, troksnis


# Tikai oriģināla vizuālos rādītājus aprēķina pirms pielāgošanas.
sp_o, ko_o, pi_o, as_o, tr_o = vizualie_parametri(ori)


# 4. IZŠĶIRTSPĒJU PIELĀGOŠANA UN APSTRĀDĀTO ATTĒLU ANALĪZE

# Apstrādāto attēlu vizuālajiem rādītājiem un salīdzinošajām
# metrikām izmanto ChatGPT attēla izšķirtspēju.
# Pārbauda, vai oriģinālu un manuālo attēlu var samazināt.
for attels in [ori, man]:
    if attels.width < mi.width or attels.height < mi.height:
        print("Kļūda: ChatGPT attēls nav mazākais abās dimensijās.")
        raise SystemExit(1)

    # Pārbauda, vai malu attiecību atšķirība nepārsniedz 1%.
    attieciba = attels.width / attels.height
    attieciba_mi = mi.width / mi.height
    if abs(attieciba / attieciba_mi - 1) > 0.01:
        print("Kļūda: attēliem ir atšķirīgas malu attiecības.")
        raise SystemExit(1)

# SSIM aprēķinam nepieciešams vismaz 7 x 7 pikseļu attēls.
if mi.width < 7 or mi.height < 7:
    print("Kļūda: attēls ir pārāk mazs SSIM aprēķinam.")
    raise SystemExit(1)

# Samazina lielākos attēlus tikai tad, ja izmēri atšķiras.
# Izveido atsevišķas versijas salīdzināšanai, nemainot sākotnējos attēlus.
if ori.size != mi.size:
    ori_sal = ori.resize(mi.size, Image.Resampling.LANCZOS)
else:
    ori_sal = ori
if man.size != mi.size:
    man_sal = man.resize(mi.size, Image.Resampling.LANCZOS)
else:
    man_sal = man

# Aprēķina apstrādāto attēlu vizuālos rādītājus pēc pielāgošanas.
sp_i, ko_i, pi_i, as_i, tr_i = vizualie_parametri(mi)
sp_m, ko_m, pi_m, as_m, tr_m = vizualie_parametri(man_sal)

# Pārveido attēlus pelēktoņos un skaitļu masīvos.
# float64 ļauj droši atņemt un kāpināt pikseļu vērtības.
peleks_ori = np.array(ori_sal.convert("L"), dtype=np.float64)
peleks_mi = np.array(mi.convert("L"), dtype=np.float64)
peleks_man = np.array(man_sal.convert("L"), dtype=np.float64)


# 5. SALĪDZINOŠO METRIKU APRĒĶINĀŠANA

# Viena funkcija aprēķina MSE, PSNR un SSIM diviem attēliem.
def salidzinat(x, y):
    # MSE: pikseļu kvadrātisko starpību vidējā vērtība.
    mse = np.sum((x - y) ** 2) / x.size

    # PSNR: izmanto MSE un maksimālo pikseļa vērtību 255.
    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 10 * np.log10(255 ** 2 / mse)

    # SSIM: 7 x 7 pikseļu logi ar vienādiem svariem.
    # K1 un K2 nosaka stabilizācijas konstantes C1 un C2.
    # use_sample_covariance=False: dalītājs ir loga pikseļu skaits.
    ssim = structural_similarity(
        x, y, data_range=255, win_size=7,
        gaussian_weights=False, use_sample_covariance=False,
        K1=0.01, K2=0.03
    )

    # MSE izmanto aprēķinā, bet rezultātos neizvada.
    return psnr, ssim


# Salīdzina katru attēlu pāri vienā un tajā pašā izšķirtspējā.
psnr_oi, ssim_oi = salidzinat(peleks_ori, peleks_mi)
psnr_om, ssim_om = salidzinat(peleks_ori, peleks_man)
psnr_im, ssim_im = salidzinat(peleks_mi, peleks_man)


# 6. REZULTĀTU IZVADE

print("\nATTĒLU KVALITĀTES SALĪDZINĀŠANA")
print(f"PSNR un SSIM aprēķinu izšķirtspēja: {mi.width} x {mi.height}\n")

# Pirmā tabula: visu attēlu sākotnējie tehniskie parametri.
# Oriģināla vizuālie rādītāji ir sākotnējā izšķirtspējā,
# apstrādāto attēlu vizuālie rādītāji - MI attēla izšķirtspējā.
print("INDIVIDUĀLIE RĀDĪTĀJI")
print("Oriģināla vizuālie rādītāji: sākotnējā izšķirtspējā.")
print("Apstrādāto attēlu vizuālie rādītāji: MI attēla izšķirtspējā.")
print(f"{'Rādītājs':<25}{'Oriģināls':>17}{'ChatGPT':>17}{'Manuāli':>17}")
print("-" * 76)
print(f"{'Izšķirtspēja':<25}{izsk_ori:>17}{izsk_mi:>17}{izsk_man:>17}")
print(f"{'Faila izmērs (KB)':<25}{izm_ori:>17.1f}{izm_mi:>17.1f}{izm_man:>17.1f}")
print(f"{'Spilgtums':<25}{sp_o:>17.2f}{sp_i:>17.2f}{sp_m:>17.2f}")
print(f"{'Kontrasts':<25}{ko_o:>17.2f}{ko_i:>17.2f}{ko_m:>17.2f}")
print(f"{'Piesātinājums (%)':<25}{pi_o:>17.2f}{pi_i:>17.2f}{pi_m:>17.2f}")
print(f"{'Asums':<25}{as_o:>17.2f}{as_i:>17.2f}{as_m:>17.2f}")
print(f"{'Trokšņa novērtējums':<25}{tr_o:>17.3f}{tr_i:>17.3f}{tr_m:>17.3f}")
print("-" * 76)

# Otrā tabula: visu trīs attēlu pāru salīdzinošās metrikas.
print("\nSALĪDZINOŠĀS METRIKAS")
print(f"{'Salīdzinājums':<25}{'PSNR (dB)':>17}{'SSIM':>17}")
print("-" * 59)
print(f"{'Oriģināls – ChatGPT':<25}{psnr_oi:>17.2f}{ssim_oi:>17.4f}")
print(f"{'Oriģināls – Manuāli':<25}{psnr_om:>17.2f}{ssim_om:>17.4f}")
print(f"{'ChatGPT – Manuāli':<25}{psnr_im:>17.2f}{ssim_im:>17.4f}")
print("-" * 59)
