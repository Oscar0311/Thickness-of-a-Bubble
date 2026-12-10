import os, sys, re, argparse, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
#  ESTILO DE GRÁFICAS (Calidad de Reporte Académico)
# ══════════════════════════════════════════════════════════════════════════════
STYLE = {
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.edgecolor":    "black",
    "axes.linewidth":    0.8,
    "axes.grid":         False,
    "xtick.color":       "black",
    "ytick.color":       "black",
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "font.family":       "serif",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "savefig.dpi":       200,
    "savefig.bbox":      "tight",
}
plt.rcParams.update(STYLE)

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTES FÍSICAS
# ══════════════════════════════════════════════════════════════════════════════
N_SOAP      = 1.338
WAVELENGTHS = [420, 515, 630]  # nm  → B, G, R
WAVE_GREEN  = 515              # Canal de control para contar aros
E_MIN, E_MAX = 0, 1200          # nm (Límites físicos de espesor)
NY = 1200                       # Pasos en el mapa de color teórico
NR_THEORY = 300                 # Pasos radiales
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TIMESTAMP_RE = re.compile(r"IMG_(\d{8})_(\d{6})", re.IGNORECASE)


# ══════════════════════════════════════════════════════════════════════════════
#  1. MODELO TEÓRICO DE INTERFERENCIA
# ══════════════════════════════════════════════════════════════════════════════
def reflectance(phase, C01, C02):
    cp  = np.cos(phase)
    eps = 1e-30
    rs  = C01**2 * (1 - cp) / (1 + C01**4 - 2*C01**2*cp + eps)
    rp  = C02**2 * (1 - cp) / (1 + C02**4 - 2*C02**2*cp + eps)
    return rs + rp

def fresnel(theta, n2):
    K   = np.cos(theta)
    I   = np.sin(theta)
    J   = np.sqrt(max(n2 - I**2, 1e-12))
    C01 = (K - J)       / (K + J       + 1e-30)
    C02 = (n2*K - J)    / (n2*K + J    + 1e-30)
    return C01, C02, J

def incidence_angle(xr, Rad, H, h):
    if xr < 1e-9:
        return 0.0
    alpha = np.arcsin(np.clip(xr / Rad, -1.0, 1.0))
    beta  = np.arctan(xr / (Rad - Rad*np.cos(alpha) + H - h + 1e-9))
    return min(alpha + beta, np.pi/2 - 0.005)

def build_color_map(H, h, D):
    n2     = N_SOAP**2
    e_vals = np.linspace(E_MIN, E_MAX, NY)
    x_cm   = np.linspace(0, D/2, NR_THEORY)
    Rad    = (D**2/4 + h**2) / (2*h)
    cmap   = np.zeros((NY, NR_THEORY, 3))

    for xi, xr in enumerate(x_cm):
        theta        = incidence_angle(xr, Rad, H, h)
        C01, C02, J  = fresnel(theta, n2)
        for yi, d in enumerate(e_vals):
            rgb = []
            for lam in WAVELENGTHS:
                ph = 4*np.pi / lam * J * d
                rgb.append(reflectance(ph, C01, C02))
            cmap[yi, xi, 0] = rgb[2]        # R
            cmap[yi, xi, 1] = rgb[1]        # G
            cmap[yi, xi, 2] = rgb[0]        # B

    vmax = cmap.max()
    cmap_global = cmap / vmax if vmax > 0 else cmap
    cmap_disp = np.clip(cmap_global**(1/2.2), 0, 1)
    return cmap_disp, e_vals, x_cm


# ══════════════════════════════════════════════════════════════════════════════
#  2. SEGMENTACIÓN Y EXTRACCIÓN RADIAL
# ══════════════════════════════════════════════════════════════════════════════
def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"), dtype=float)

def subtract_background(photo_arr, bg_arr):
    photo_mean = photo_arr.mean() + 1e-3
    bg_mean    = bg_arr.mean()    + 1e-3
    bg_scaled  = bg_arr * (photo_mean / bg_mean)
    result     = photo_arr.astype(float) - bg_scaled.astype(float)
    result     = np.clip(result, 0, 255)
    
    out = np.zeros_like(result)
    for c in range(3):
        ch = result[:,:,c]
        lo, hi = np.percentile(ch[ch > 5], [2, 98]) if (ch > 5).any() else (0, 255)
        if hi > lo:
            out[:,:,c] = np.clip((ch - lo) / (hi - lo) * 255, 0, 255)
        else:
            out[:,:,c] = ch
    return out

def find_bubble_center_radius(arr):
    gray = arr.mean(axis=2)
    thresh = gray > gray.max() * 0.12
    ys, xs = np.where(thresh)
    if len(xs) < 10:
        h, w = arr.shape[:2]
        return w//2, h//2, min(w, h)//3
    cx = int(np.median(xs))
    cy = int(np.median(ys))
    r_estimated = int((np.percentile(xs, 95) - np.percentile(xs, 5)) / 2)
    return cx, cy, r_estimated

def extract_clean_radial_profile(arr, cx, cy, max_r):
    h, w = arr.shape[:2]
    r_arr = np.arange(max_r)
    target_angles = np.linspace(np.pi/2 - 0.25, np.pi/2 + 0.25, 20)
    profiles = []

    for ang in target_angles:
        xs = np.clip(np.round(cx + r_arr * np.cos(ang)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy + r_arr * np.sin(ang)).astype(int), 0, h - 1)
        profiles.append(arr[ys, xs, 1])  # Canal verde de control
    return r_arr, np.mean(profiles, axis=0)


# ══════════════════════════════════════════════════════════════════════════════
#  3. ANALISIS DE ESPESORES Y GEOMETRÍA
# ══════════════════════════════════════════════════════════════════════════════
def analyze_rings_and_thickness(r_px, intensity, spx):
    smooth_intensity = gaussian_filter1d(intensity, sigma=2.5)
    peaks, _ = find_peaks(smooth_intensity, distance=int(spx * 0.04), prominence=6.0)
    num_rings = len(peaks)
    
    if num_rings > 0:
        control_r = [0]
        control_d = [25]  # Centro casi negro, espesor mínimo aproximado en nm
        for m, peak_idx in enumerate(peaks):
            control_r.append(r_px[peak_idx])
            d_approx = ((m + 0.5) * WAVE_GREEN) / (2 * N_SOAP)
            control_d.append(d_approx)
            
        if control_r[-1] < r_px[-1]:
            control_r.append(r_px[-1])
            control_d.append(control_d[-1] + 130)
            
        thickness_profile = np.interp(r_px, control_r, control_d)
    else:
        thickness_profile = np.linspace(25, 650, len(r_px))

    return smooth_intensity, peaks, num_rings, thickness_profile

def build_symmetric_circular_map(thickness_profile, r_px_arr, cmap_disp, out_size=600):
    cx = cy = out_size // 2
    R_max_px = out_size // 2 - 2
    ys_grid, xs_grid = np.mgrid[0:out_size, 0:out_size]
    dx = xs_grid - cx; dy = ys_grid - cy
    r_px = np.sqrt(dx**2 + dy**2)
    
    r_frac = np.clip(r_px / R_max_px, 0, 1)
    r_idx = r_frac * (len(r_px_arr) - 1)

    f_r = np.floor(r_idx).astype(int)
    c_r = np.clip(f_r + 1, 0, len(r_px_arr) - 1)
    wr = r_idx - f_r

    d_nm_grid = (1 - wr) * thickness_profile[f_r] + wr * thickness_profile[c_r]
    d_nm_grid = np.clip(d_nm_grid, E_MIN, E_MAX)

    xi_grid = np.clip((r_frac * (NR_THEORY - 1)).astype(int), 0, NR_THEORY - 1)
    yi_grid = np.clip(((d_nm_grid - E_MIN) / (E_MAX - E_MIN) * (NY - 1)).astype(int), 0, NY - 1)

    img = cmap_disp[yi_grid, xi_grid, :]
    img[r_px > R_max_px] = 0.0
    return (img * 255).clip(0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
#  4. PIPELINE PRINCIPAL POR CARPETA CON NUEVAS GRÁFICAS
# ══════════════════════════════════════════════════════════════════════════════
def process_bubble_pipeline(bubble_dir, bubble_id, D, H, scale_px_per_cm=None):
    print(f"\n{'─'*60}\n Ejecutando Pipeline Expandido — Burbuja {bubble_id}")

    h_film = 2.0  
    bg_path = next((os.path.join(bubble_dir, f) for f in os.listdir(bubble_dir) 
                    if os.path.splitext(f)[0].lower() == "fondo" and os.path.splitext(f)[1].lower() in IMG_EXTS), None)
    bg_arr = load_rgb(bg_path) if bg_path else None

    photos = []
    for f in sorted(os.listdir(bubble_dir)):
        if os.path.splitext(f)[1].lower() in IMG_EXTS and TIMESTAMP_RE.search(f):
            dt = datetime.strptime(TIMESTAMP_RE.search(f).group(1) + TIMESTAMP_RE.search(f).group(2), "%Y%m%d%H%M%S")
            photos.append((dt, os.path.join(bubble_dir, f)))
    photos.sort(key=lambda x: x[0])

    if not photos:
        print("    ⚠️ No se encontraron imágenes secuenciales con marcas de tiempo.")
        return
    t0 = photos[0][0]

    # Estructura limpia de directorios según lo solicitado
    mkd = lambda name: os.makedirs(os.path.join(bubble_dir, name), exist_ok=True) or os.path.join(bubble_dir, name)
    dir_sf  = mkd("sinFondo")
    dir_mc  = mkd("mapasCirculares")
    dir_dat = mkd("datos")
    dir_prof = mkd("perfilesGrosor")
    dir_geom = mkd("geometriaBurbuja")
    dir_stat = mkd("estadisticas")

    # Mapeo Teórico Base
    cmap_disp, e_vals, x_cm_theory = build_color_map(H, h_film, D)

    # Gráfico A: Guardar el mapa de color teórico estático en 'perfilesGrosor'
    fig_map, ax_map = plt.subplots(figsize=(6, 4))
    ax_map.imshow(cmap_disp, extent=[0, D/2, E_MIN, E_MAX], aspect='auto', origin='lower')
    ax_map.set_title("Mapa de Color Teórico de Interferencia")
    ax_map.set_xlabel("Radio de la Burbuja $r$ (cm)")
    ax_map.set_ylabel("Espesor Estimado $d$ (nm)")
    fig_map.tight_layout()
    fig_map.savefig(os.path.join(dir_prof, "mapa_color_teorico_calibracion.png"))
    plt.close(fig_map)

    # Listas para almacenar métricas temporales (estadísticas)
    time_series = []
    avg_thickness_series = []
    ring_count_series = []

    for idx, (dt, photo_path) in enumerate(photos):
        t_sec = int((dt - t0).total_seconds())
        photo_arr = load_rgb(photo_path)

        if bg_arr is not None:
            if bg_arr.shape != photo_arr.shape:
                bg_scaled = np.array(Image.fromarray(bg_arr.astype(np.uint8)).resize((photo_arr.shape[1], photo_arr.shape[0]), Image.LANCZOS), dtype=float)
            else:
                bg_scaled = bg_arr
            sub_arr = subtract_background(photo_arr, bg_scaled)
        else:
            sub_arr = photo_arr.copy()

        # Guardar imagen procesada
        Image.fromarray(np.clip(sub_arr, 0, 255).astype(np.uint8)).save(os.path.join(dir_sf, f"sf_{t_sec}s.png"))

        cx, cy, auto_r = find_bubble_center_radius(sub_arr)
        spx = scale_px_per_cm if scale_px_per_cm is not None else auto_r / (D/2)
        bubble_r_px = int(spx * D/2)

        r_px, intensity_g = extract_clean_radial_profile(sub_arr, cx, cy, bubble_r_px)
        r_cm = r_px / spx

        smooth_y, picos, n_aros, d_perfil = analyze_rings_and_thickness(r_px, intensity_g, spx)
        print(f"    [{idx+1}/{len(photos)}] t={t_sec}s -> {os.path.basename(photo_path)} | Aros: {n_aros}")

        # Guardar series de tiempo para análisis global final
        time_series.append(t_sec)
        avg_thickness_series.append(np.mean(d_perfil))
        ring_count_series.append(n_aros)

        # Exportar CSV de datos numéricos puros
        np.savetxt(os.path.join(dir_dat, f"perfil_radial_t{t_sec}s.csv"), 
                   np.column_stack([r_cm, r_px, intensity_g, d_perfil]), delimiter=",",
                   header="r_cm,r_px,intensidad_verde,grosor_nm", comments="")

        # Guardar el mapa circular concéntrico renderizado
        circ_img = build_symmetric_circular_map(d_perfil, r_px, cmap_disp, out_size=600)
        Image.fromarray(circ_img).save(os.path.join(dir_mc, f"mapaCircular{idx+1}.png"))

        # Gráfico B: Espesor d(r) vs Distancia (Ahora en 'perfilesGrosor')
        fig_p, ax_p = plt.subplots(figsize=(6, 3.5))
        ax_p.plot(r_cm, d_perfil, color="darkblue", lw=1.6, label="Espesor $d(r)$")
        ax_p.scatter(r_cm[picos], d_perfil[picos], color="crimson", zorder=3, label=f"{n_aros} Aros")
        ax_p.set_xlabel("Radio $r$ (cm)")
        ax_p.set_ylabel("Espesor del Film (nm)")
        ax_p.set_xlim(0, D/2)
        ax_p.set_ylim(0, E_MAX)
        ax_p.legend(loc="upper left")
        ax_p.grid(True, linestyle=":", alpha=0.5)
        fig_p.tight_layout()
        fig_p.savefig(os.path.join(dir_prof, f"perfil_grafico_{idx+1}.png"))
        plt.close(fig_p)

        # Gráfico C: Sección Transversal Física de la Superficie de la Burbuja (En 'geometriaBurbuja')
        # Modelo semiesférico: z(r) = sqrt(Rad^2 - r^2) + offset para observar el casquete y el espesor
        Rad_geom = (D**2/4 + h_film**2) / (2*h_film)
        z_bubble = np.sqrt(np.maximum(Rad_geom**2 - r_cm**2, 0)) - (Rad_geom - h_film)
        
        fig_g, ax_g = plt.subplots(figsize=(6, 3.5))
        ax_g.plot(r_cm, z_bubble, color="black", lw=1.2, linestyle="--", label="Semiesfera Base")
        # Magnificamos visualmente el grosor (nm -> cm * 1e4) solo para ilustrar la distribución del film sobre el menisco
        ax_g.fill_between(r_cm, z_bubble, z_bubble + (d_perfil * 1e-5), color="teal", alpha=0.6, label="Perfil de Capa (Escalada)")
        ax_g.set_xlabel("Distancia Radial desde el Centro $r$ (cm)")
        ax_g.set_ylabel("Altura del Casquete $z$ (cm)")
        ax_g.set_title(f"Sección Transversal de la Película — t = {t_sec}s")
        ax_g.legend(loc="upper right")
        ax_g.axis("equal")
        ax_g.grid(True, linestyle=":", alpha=0.4)
        fig_g.tight_layout()
        fig_g.savefig(os.path.join(dir_geom, f"seccion_transversal_{idx+1}.png"))
        plt.close(fig_g)

    # Gráfico D: Panel General de Estadísticas de la Corrida (En 'estadisticas')
    if len(time_series) > 1:
        fig_s, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(11, 4))
        
        # Subplot 1: Degradación del espesor promedio temporal
        ax_s1.plot(time_series, avg_thickness_series, "o-", color="darkgreen", lw=1.5)
        ax_s1.set_xlabel("Tiempo Transcurrido $t$ (s)")
        ax_s1.set_ylabel("Espesor Promedio Temporal $\\langle d \\rangle$ (nm)")
        ax_s1.set_title("Dinámica de Adelgazamiento del Film")
        ax_s1.grid(True, linestyle=":")
        
        # Subplot 2: Evolución de aros detectados
        ax_s2.plot(time_series, ring_count_series, "s--", color="purple", lw=1.5)
        ax_s2.set_xlabel("Tiempo Transcurrido $t$ (s)")
        ax_s2.set_ylabel("Número de Aros de Interferencia")
        ax_s2.set_title("Evolución del Gradiente por Conteo")
        ax_s2.grid(True, linestyle=":")
        
        fig_s.tight_layout()
        fig_s.savefig(os.path.join(dir_stat, "analisis_temporal_burbuja.png"))
        plt.close(fig_s)

    print(f" ✓ Procesamiento completo finalizado para la carpeta.")


def main():
    parser = argparse.ArgumentParser(description="Pipeline Unificado de Burbujas de Jabón por Conteo Radial de Aros")
    parser.add_argument("root",   help="Carpeta contenedora de las series experimentales")
    parser.add_argument("--D",    type=float, default=5.0, help="Diámetro del aro en cm")
    parser.add_argument("--H",    type=float, default=10.0, help="Distancia focal/cámara")
    parser.add_argument("--scale", type=float, default=None, help="Escala fija px/cm")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists(): sys.exit(1)

    pattern = re.compile(r"^burbuja(\d+)$", re.IGNORECASE)
    bubble_dirs = sorted([(int(pattern.match(d).group(1)), str(root / d)) for d in os.listdir(root) 
                          if pattern.match(d) and os.path.isdir(root / d)], key=lambda x: x[0])

    for bid, bdir in bubble_dirs:
        try:
            process_bubble_pipeline(bdir, bid, args.D, args.H, args.scale)
        except Exception as e:
            import traceback; traceback.print_exc()

if __name__ == "__main__":
    main()
