# ============================================================
# CELL B — Interactive ANPR Interface (run after Cell A)
# ============================================================
# Requires: plate_enhancer.pth, best_crnn.pth, YOLO weights
# All model classes must be defined (run Cell A first)
# ============================================================
import ipywidgets as widgets
from IPython.display import display, clear_output
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Load all models ──────────────────────────────────────────
from ultralytics import YOLO

print("Loading models...")

enhancer = PlateEnhancer(channels=32, n_blocks=6).to(device)
enhancer.load_state_dict(torch.load('/kaggle/working/plate_enhancer.pth',
                                     map_location=device))
enhancer.eval()
print("  ✅ PlateEnhancer")

ocr_model = CRNN(num_classes).to(device)
ocr_model.load_state_dict(torch.load('/kaggle/working/best_crnn.pth',
                                      map_location=device))
ocr_model.eval()
print("  ✅ CRNN OCR")

plate_model   = YOLO("/kaggle/working/anpr_project/plate_detector/weights/best.pt")
general_model = YOLO("yolov8n.pt")
print("  ✅ YOLO detectors")

# ── Enhancement helpers ───────────────────────────────────────
def cv2_enhance(gray):
    blur     = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp    = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(sharp)
    return cv2.fastNlMeansDenoising(enhanced, h=10)

def enhance_plate(crop_bgr, use_nn=True):
    """Returns (display_gray_np, ocr_tensor)"""
    crop_resized = cv2.resize(crop_bgr, (128, 32))
    gray         = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
    gray_cv      = cv2_enhance(gray)

    if use_nn:
        with torch.no_grad():
            t = transforms.ToTensor()(Image.fromarray(gray_cv))
            t = t.unsqueeze(0).to(device)
            restored      = enhancer(t)
            restored_down = F.interpolate(restored, size=(32,128),
                                          mode='bilinear', align_corners=False)
        gray_out = (restored_down.squeeze().cpu().numpy() * 255).astype(np.uint8)
    else:
        gray_out = gray_cv

    tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])(Image.fromarray(gray_out)).unsqueeze(0).to(device)

    return gray_out, tensor

def run_ocr(tensor):
    with torch.no_grad():
        return decode_ctc(ocr_model(tensor).argmax(2).squeeze(1))

# ── Full pipeline ─────────────────────────────────────────────
def run_pipeline(img_path, use_nn=True, conf=0.4):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_rgb      = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_h, img_w = img_rgb.shape[:2]

    general_res = general_model(img_rgb, classes=[0,2,3,5,7], conf=0.4, verbose=False)
    plate_res   = plate_model(img_rgb, conf=conf, verbose=False)
    annotated   = general_res[0].plot().copy()

    plates = []
    for box in plate_res[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_score      = float(box.conf[0])
        pad  = 4
        crop = img_bgr[max(0,y1-pad):min(img_h,y2+pad),
                       max(0,x1-pad):min(img_w,x2+pad)]
        if crop.size == 0:
            continue

        # Raw path
        raw_gray   = cv2.cvtColor(cv2.resize(crop,(128,32)), cv2.COLOR_BGR2GRAY)
        raw_tensor = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize((0.5,),(0.5,))
        ])(Image.fromarray(raw_gray)).unsqueeze(0).to(device)
        raw_text   = run_ocr(raw_tensor)

        # Enhanced path
        enh_gray, enh_tensor = enhance_plate(crop, use_nn=use_nn)
        enh_text             = run_ocr(enh_tensor)

        plates.append({
            'box': (x1,y1,x2,y2), 'conf': conf_score,
            'raw_gray': raw_gray,  'raw_text': raw_text,
            'enh_gray': enh_gray,  'enh_text': enh_text,
            'crop_bgr': crop,
        })

        cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,200,255), 3)
        cv2.putText(annotated, f"{enh_text} ({conf_score:.2f})",
                    (x1, max(0,y1-12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    return {'annotated': annotated, 'plates': plates, 'img_path': img_path}

# ── Display ───────────────────────────────────────────────────
def show(result):
    with out:
        clear_output(wait=True)
        if result is None:
            print("❌ Could not read image.")
            return

        if not result['plates']:
            print("⚠ No plates detected — try lowering the confidence slider.")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(result['annotated'])
            ax.axis('off')
            ax.set_title(os.path.basename(result['img_path']))
            plt.tight_layout(); plt.show()
            return

        n = len(result['plates'])
        fig = plt.figure(figsize=(15, 4 + 3.2 * n))
        gs  = gridspec.GridSpec(1 + n, 3, figure=fig,
                                hspace=0.45, wspace=0.25)

        # Full scene
        ax0 = fig.add_subplot(gs[0, :])
        ax0.imshow(result['annotated'])
        ax0.axis('off')
        ax0.set_title(f"📷  {os.path.basename(result['img_path'])}", fontsize=12)

        for i, p in enumerate(result['plates']):
            r = i + 1

            # Col 0 — original BGR crop
            ax_orig = fig.add_subplot(gs[r, 0])
            ax_orig.imshow(cv2.cvtColor(
                cv2.resize(p['crop_bgr'], (256,64)), cv2.COLOR_BGR2RGB))
            ax_orig.set_title("Original crop", fontsize=10)
            ax_orig.axis('off')

            # Col 1 — raw grayscale + OCR
            ax_raw = fig.add_subplot(gs[r, 1])
            ax_raw.imshow(p['raw_gray'], cmap='gray')
            ax_raw.set_title(f'Raw OCR: "{p["raw_text"]}"',
                             fontsize=10, color='tomato')
            ax_raw.axis('off')

            # Col 2 — enhanced + OCR
            ax_enh = fig.add_subplot(gs[r, 2])
            ax_enh.imshow(p['enh_gray'], cmap='gray')
            ax_enh.set_title(f'Enhanced OCR: "{p["enh_text"]}"',
                             fontsize=11, color='green', fontweight='bold')
            ax_enh.axis('off')

        plt.tight_layout()
        plt.show()

        # ── Results table ──
        print(f"\n  {'#':<4} {'Raw OCR':<16} {'Enhanced OCR':<16} {'Det. Conf'}")
        print("  " + "─" * 48)
        for i, p in enumerate(result['plates']):
            same = "✓" if p['raw_text'] == p['enh_text'] else "≠"
            print(f"  {i+1:<4} {p['raw_text']:<16} {p['enh_text']:<16} "
                  f"{p['conf']:.2f}  {same}")

# ── Build image list ──────────────────────────────────────────
SOURCE = '/kaggle/input/datasets/saisirishan/indian-vehicle-dataset'
all_imgs = [
    os.path.join(r, f)
    for r, _, files in os.walk(SOURCE)
    for f in files
    if f.lower().endswith(('.jpg','.jpeg','.png'))
]
print(f"\nDataset: {len(all_imgs)} images available")

# ── State ─────────────────────────────────────────────────────
S = {'result': None, 'use_nn': True, 'conf': 0.4}

# ── Widgets ───────────────────────────────────────────────────
btn_rand  = widgets.Button(description="🎲 Random",
                            button_style='primary',
                            layout=widgets.Layout(width='130px', height='36px'))
btn_nn    = widgets.Button(description="🔬 NN: ON",
                            button_style='success',
                            layout=widgets.Layout(width='130px', height='36px'))
btn_retry = widgets.Button(description="🔄 Re-run",
                            button_style='info',
                            layout=widgets.Layout(width='130px', height='36px'))
slider    = widgets.FloatSlider(
                value=0.4, min=0.1, max=0.9, step=0.05,
                description='Conf:',
                style={'description_width': '40px'},
                continuous_update=False,
                layout=widgets.Layout(width='280px'))
upload    = widgets.FileUpload(
                accept='image/*', multiple=False,
                description='📁 Upload',
                layout=widgets.Layout(width='130px', height='36px'))
status    = widgets.Label(value="Ready — click Random Image to begin")
out       = widgets.Output()

def _run(path):
    status.value = f"⏳ Processing {os.path.basename(path)}…"
    S['result']  = run_pipeline(path, use_nn=S['use_nn'], conf=S['conf'])
    show(S['result'])
    n = len(S['result']['plates']) if S['result'] else 0
    status.value = f"✅ Done — {n} plate(s) found in {os.path.basename(path)}"

def on_random(_):
    _run(random.choice(all_imgs))

def on_retry(_):
    if S['result']:
        _run(S['result']['img_path'])

def on_nn_toggle(_):
    S['use_nn']       = not S['use_nn']
    btn_nn.description  = f"🔬 NN: {'ON' if S['use_nn'] else 'OFF'}"
    btn_nn.button_style = 'success' if S['use_nn'] else 'warning'
    if S['result']:
        _run(S['result']['img_path'])

def on_conf(change):
    S['conf'] = change['new']
    if S['result']:
        _run(S['result']['img_path'])

def on_upload(change):
    if not upload.value:
        return
    name    = list(upload.value.keys())[0]
    content = upload.value[name]['content']
    tmp     = '/kaggle/working/_upload_tmp.jpg'
    with open(tmp, 'wb') as f:
        f.write(content)
    _run(tmp)

btn_rand.on_click(on_random)
btn_retry.on_click(on_retry)
btn_nn.on_click(on_nn_toggle)
slider.observe(on_conf, names='value')
upload.observe(on_upload, names='value')

# ── Render UI ─────────────────────────────────────────────────
header   = widgets.HTML("""
    <div style="padding:8px 0">
      <h3 style="margin:0 0 4px 0">🚗 Indian ANPR — Enhanced Pipeline</h3>
      <small style="color:#666">
        <b>Random</b> picks a dataset image ·
        <b>NN toggle</b> switches neural enhance on/off (re-runs instantly) ·
        <b>Conf slider</b> adjusts plate detection threshold ·
        <b>Upload</b> tests your own photo
      </small>
    </div>""")
controls = widgets.HBox(
    [btn_rand, btn_nn, btn_retry, slider, upload],
    layout=widgets.Layout(gap='8px', align_items='center', margin='4px 0'))

display(widgets.VBox([header, controls, status, out],
                     layout=widgets.Layout(width='100%')))

# Auto-start
on_random(None)