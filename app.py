"""Weather Image Classifier - Gradio demo.  Run:  python app.py"""
import os, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, keras, gradio as gr
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
model = keras.models.load_model(os.path.join(HERE, "model", "weather_classifier.keras"))
KEYS = ["cloudy", "foggy", "rainy", "shine", "sunrise"]          # model output order
INFO = {
    "cloudy":  dict(en="Cloudy",  ar="غائم",    emoji="☁️", bg="linear-gradient(160deg,#c9d6e2,#8ea3b8 55%,#60748a)", acc="#3d5a80", ink="#17283b"),
    "foggy":   dict(en="Foggy",   ar="ضباب",    emoji="🌫️", bg="linear-gradient(160deg,#f1f3f4,#d3d9dc 55%,#aab4b9)", acc="#5f7078", ink="#26323a"),
    "rainy":   dict(en="Rainy",   ar="ممطر",    emoji="🌧️", bg="linear-gradient(160deg,#4b6584,#2c3e57 55%,#18222f)", acc="#7fb4f0", ink="#eaf2fb"),
    "shine":   dict(en="Sunny",   ar="مشمس",    emoji="☀️", bg="linear-gradient(160deg,#6ec6ff,#3b9cf0 55%,#1f6fd1)", acc="#ffb400", ink="#0b2a52"),
    "sunrise": dict(en="Sunrise", ar="شروق",    emoji="🌅", bg="linear-gradient(160deg,#ffd29d,#ff8e72 50%,#8a4fa3)", acc="#ff5e3a", ink="#3a1631"),
}

def scene(k):
    r = random.Random(7)
    if k == "shine":
        rays = "".join(f'<rect x="196" y="14" width="8" height="30" rx="4" transform="rotate({a} 200 90)" fill="#ffe27a"/>' for a in range(0, 360, 30))
        body = f'<g class="spin">{rays}</g><circle cx="200" cy="90" r="38" fill="#ffd23f"/><circle cx="200" cy="90" r="38" fill="url(#glow)"/>'
    elif k == "cloudy":
        c = lambda x, y, s, cl: f'<g class="{cl}" transform="translate({x} {y}) scale({s})"><ellipse cx="60" cy="40" rx="55" ry="24" fill="#fff" opacity=".92"/><circle cx="40" cy="26" r="24" fill="#fff" opacity=".92"/><circle cx="76" cy="20" r="30" fill="#fff" opacity=".92"/></g>'
        body = c(30, 40, 1.1, "drift") + c(210, 80, .8, "drift2") + c(120, 120, .6, "drift")
    elif k == "rainy":
        drops = "".join(f'<line class="drop" x1="{x}" y1="0" x2="{x-5}" y2="14" style="animation-delay:{r.random()*1.2:.2f}s;animation-duration:{.7+r.random()*.5:.2f}s"/>' for x in (r.randint(20, 380) for _ in range(34)))
        body = '<g class="drift"><ellipse cx="190" cy="50" rx="95" ry="30" fill="#6c7f99"/><circle cx="140" cy="44" r="32" fill="#6c7f99"/><circle cx="220" cy="34" r="40" fill="#76889f"/></g>' + f'<g stroke="#9fd0ff" stroke-width="2.4" stroke-linecap="round">{drops}</g>'
    elif k == "foggy":
        body = '<g style="filter:blur(7px)">' + "".join(f'<rect class="{"drift" if i%2 else "drift2"}" x="-40" y="{20+i*40}" width="480" height="30" rx="15" fill="#fff" opacity="{.85-i*.1:.2f}"/>' for i in range(5)) + '</g>'
    else:
        body = '<circle class="rise" cx="200" cy="150" r="46" fill="#fff1b8"/><circle class="rise" cx="200" cy="150" r="46" fill="url(#glow)"/><path d="M0 170 Q70 130 140 165 T290 160 T400 150 V240 H0Z" fill="#4a2a5c"/><path d="M0 200 Q90 175 180 200 T400 190 V240 H0Z" fill="#2f1a3f"/>'
    return f'''<svg viewBox="0 0 400 240" class="scene" xmlns="http://www.w3.org/2000/svg">
      <defs><radialGradient id="glow"><stop offset="0" stop-color="#fff" stop-opacity=".7"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient></defs>{body}</svg>'''

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Figtree:wght@400;600&display=swap');
.gradio-container{font-family:'Figtree','Segoe UI',Tahoma,sans-serif!important;background:linear-gradient(160deg,#1d2b64,#3a2c6e 55%,#8a4fa3)!important;min-height:100vh}
footer{display:none!important}
#hero{text-align:center;padding:26px 10px 6px;color:#fff}
#hero h1{font-family:'Bricolage Grotesque','Segoe UI',sans-serif;font-weight:800;font-size:clamp(30px,5vw,52px);margin:0;letter-spacing:-.02em;color:#fff}
#hero p{margin:8px 0 0;opacity:.85;font-size:17px;color:#fff}
.chips{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:16px}
.chips span{background:rgba(255,255,255,.16);backdrop-filter:blur(6px);border:1px solid rgba(255,255,255,.28);padding:6px 14px;border-radius:99px;font-size:15px;color:#fff}
#up{border-radius:24px!important;overflow:hidden;border:2px dashed rgba(255,255,255,.5)!important;background:rgba(255,255,255,.12)!important}
#res{min-height:100%}
.card{border-radius:24px;padding:18px 20px 22px;box-shadow:0 18px 50px rgba(0,0,0,.28);transition:all .4s}
.scene{width:100%;border-radius:16px;display:block;background:rgba(255,255,255,.08)}
.name{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin:14px 2px 2px}
.name b{font-family:'Bricolage Grotesque','Segoe UI',sans-serif;font-size:clamp(30px,4.4vw,46px);font-weight:800;letter-spacing:-.02em;line-height:1}
.name small{font-size:20px;opacity:.75}
.big{font-family:'Bricolage Grotesque',sans-serif;font-size:22px;font-weight:700;margin:2px 2px 12px;opacity:.9}
.row{display:grid;grid-template-columns:100px 1fr 54px;gap:10px;align-items:center;margin:7px 0;font-size:15px}
.track{height:12px;border-radius:9px;background:rgba(127,127,127,.22);overflow:hidden}
.fill{height:100%;border-radius:9px;width:0;animation:grow .9s cubic-bezier(.2,.8,.2,1) forwards}
.row.top .track{height:16px}.row.top{font-weight:700}
.row em{font-style:normal;text-align:right;font-variant-numeric:tabular-nums}
.note{margin:12px 2px 0;font-size:14px;opacity:.85}
.idle{background:rgba(255,255,255,.14);backdrop-filter:blur(8px);color:#fff;border:1px solid rgba(255,255,255,.25);text-align:center;padding:60px 24px}
.idle .em{font-size:64px}.idle h3{font-family:'Bricolage Grotesque',sans-serif;font-size:26px;margin:10px 0 6px;color:#fff}
.idle p{opacity:.85;margin:0;color:#fff}
.foot{text-align:center;color:#fff;opacity:.75;font-size:14px;padding:8px 0 18px}
@keyframes grow{to{width:var(--w)}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes drift{0%,100%{transform:translateX(-16px)}50%{transform:translateX(22px)}}
@keyframes drift2{0%,100%{transform:translateX(18px)}50%{transform:translateX(-24px)}}
@keyframes fall{from{transform:translateY(-20px);opacity:0}15%{opacity:1}to{transform:translateY(250px);opacity:.3}}
@keyframes rise{from{transform:translateY(55px)}to{transform:translateY(0)}}
.spin{transform-origin:200px 90px;animation:spin 24s linear infinite}
.drift{animation:drift 9s ease-in-out infinite}.drift2{animation:drift2 12s ease-in-out infinite}
.drop{animation:fall 1s linear infinite}.rise{animation:rise 2.2s ease-out both}
@media (prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;animation-iteration-count:1!important}}
"""

HERO = f"""<style>{CSS}</style><div id="hero"><h1>Weather Eye 🌦️</h1>
<p>Drop a photo of the sky. The AI tells you what the weather looks like.</p>
<div class="chips">{''.join(f'<span>{v["emoji"]} {v["en"]} · {v["ar"]}</span>' for v in INFO.values())}</div></div>"""

IDLE = """<div class="card idle"><div class="em">🌤️</div><h3>Waiting for a photo</h3>
<p>Upload an image or pick one of the examples below.</p></div>"""

def classify(img):
    if img is None:
        return IDLE
    x = np.asarray(Image.fromarray(img).convert("RGB").resize((224, 224)), dtype="float32")[None]
    p = model.predict(x, verbose=0)[0]
    order = np.argsort(-p); top = KEYS[order[0]]; t = INFO[top]; conf = float(p[order[0]])
    rows = "".join(
        f'<div class="row {"top" if i == 0 else ""}"><span>{INFO[KEYS[j]]["emoji"]} {INFO[KEYS[j]]["en"]}</span>'
        f'<div class="track"><div class="fill" style="--w:{p[j]*100:.1f}%;background:{INFO[KEYS[j]]["acc"] if i == 0 else "rgba(127,127,127,.55)"}"></div></div>'
        f'<em>{p[j]*100:.1f}%</em></div>' for i, j in enumerate(order))
    note = ("Confident match." if conf >= 0.8 else
            "Mixed signals. This is the closest match, but the photo could fit more than one label.")
    page = f'<style>.gradio-container{{background:{t["bg"]}!important}}.gradio-container #hero,.gradio-container #hero *{{color:{t["ink"]}!important}}.foot{{color:{t["ink"]}!important}}</style>'
    return f"""{page}<div class="card" style="background:{t['bg']};color:{t['ink']};box-shadow:0 18px 50px rgba(0,0,0,.3), inset 0 0 0 1px rgba(255,255,255,.35)">
      {scene(top)}
      <div class="name"><b>{t['emoji']} {t['en']}</b><small>{t['ar']}</small></div>
      <div class="big">{conf*100:.0f}% sure</div>{rows}<div class="note">{note}</div></div>"""

with gr.Blocks(title="Weather Eye") as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            img = gr.Image(type="numpy", label="Your photo", elem_id="up", height=420)
            ex = sorted(f for f in os.listdir(os.path.join(HERE, "samples")) if f.lower().endswith((".jpg", ".png")))
            gr.Examples([os.path.join(HERE, "samples", f) for f in ex], inputs=img, label="Try an example")
        with gr.Column(scale=5):
            out = gr.HTML(IDLE, elem_id="res")
    gr.HTML('<div class="foot">MobileNetV2 fine-tuned on 1,420 weather photos · 95.3% accuracy on held-out test images</div>')
    img.change(classify, img, out, show_progress="minimal")

if __name__ == "__main__":
    demo.launch(inbrowser=True)
