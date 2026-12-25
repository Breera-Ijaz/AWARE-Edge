import base64, io, json, time, webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Timer
from PIL import Image, ImageOps
import psutil
import torch
from torchvision.models import (
    mobilenet_v2, MobileNet_V2_Weights,
    resnet50, ResNet50_Weights
)

torch.set_num_threads(1)
cache = {}
weights = {
    "light": MobileNet_V2_Weights.DEFAULT,
    "heavy": ResNet50_Weights.DEFAULT
}

def model_prediction(kind, image):
    if kind not in cache:
        print("Loading model:", kind, flush=True)
        builder = mobilenet_v2 if kind == "light" else resnet50
        cache[kind] = builder(weights=weights[kind]).eval()

    start = time.perf_counter()
    x = weights[kind].transforms()(image).unsqueeze(0)

    with torch.inference_mode():
        p = torch.softmax(cache[kind](x)[0], dim=0)

    values, indices = torch.topk(p, 5)
    labels = weights[kind].meta["categories"]

    top = [
        {"label": labels[int(i)], "confidence": round(float(v)*100, 2)}
        for v, i in zip(values, indices)
    ]

    latency = (time.perf_counter()-start)*1000
    return top, latency

def predict(d):
    start = time.perf_counter()

    raw = base64.b64decode(
        d["image"].split(",", 1)[-1], validate=True
    )

    with Image.open(io.BytesIO(raw)) as im:
        if im.width*im.height > 20000000:
            raise ValueError("Image too large.")
        image = ImageOps.exif_transpose(im).convert("RGB")

    mode, profile = d["mode"], d["profile"]
    threshold = float(d["threshold"])

    if mode not in ("light","heavy","adaptive") or profile not in ("available","constrained","live") or not 0<=threshold<=100:
        raise ValueError("Invalid inference options.")

    real_ram = psutil.virtual_memory().available/1048576
    cpu = psutil.cpu_percent(interval=.05)
    ram = real_ram

    if profile == "available":
        cpu, ram = 25, 2048
    elif profile == "constrained":
        cpu, ram = 95, 128

    if mode == "heavy":
        if real_ram < 768:
            raise ValueError("Not enough actual free RAM.")
        top, latency = model_prediction("heavy", image)
        selected = "ResNet50"
        reason = "Heavy-only baseline."
        light_conf = None
    else:
        top, latency = model_prediction("light", image)
        selected = "MobileNetV2"
        light_conf = top[0]["confidence"]

        reason = "Light-only baseline." if mode == "light" else "Light model confidence meets threshold."

        if mode == "adaptive" and light_conf < threshold:
            if cpu <= 75 and ram >= 512 and psutil.virtual_memory().available/1048576 >= 768:
                top, heavy_time = model_prediction("heavy", image)
                latency += heavy_time
                selected = "ResNet50"
                reason = "Low confidence and sufficient resources: escalated."
            else:
                reason = "Low confidence but resources limited: retained light model."

    return {
        "top": top,
        "model": selected,
        "light_confidence": light_conf,
        "reason": reason,
        "cpu": round(cpu,1),
        "ram": round(ram,1),
        "rss": round(psutil.Process().memory_info().rss/1048576,2),
        "inference_ms": round(latency,2),
        "total_ms": round((time.perf_counter()-start)*1000,2)
    }

HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>AWARE-Edge Object Lab</title>
<style>
*{box-sizing:border-box}
body{font:16px system-ui;margin:0;background:#eff5f4;color:#102d3a}
header{background:#102d3a;color:white;padding:24px 6%}
main{max-width:1000px;margin:auto;padding:24px}
section{background:white;padding:24px;border-radius:12px;margin-bottom:16px}
label{display:block;margin:15px 0 5px;font-weight:bold}
button,select,input{font:inherit;padding:12px;border:1px solid #b5c8c7;border-radius:7px}
button{background:#087e74;color:white;cursor:pointer}
button:disabled{opacity:.6}
img{max-width:100%;max-height:300px;display:block;margin:15px 0}
pre{white-space:pre-wrap;font:16px/1.6 system-ui}
.note{color:#536b72}
</style>
</head>
<body>
<header>
<h1>AWARE-Edge</h1>
General Object Classification | ImageNet Models
</header>
<main>
<section>
<h2>Upload an image</h2>

<button type="button" id="choose">CHOOSE IMAGE FILE</button>
<input hidden type="file" id="f" accept="image/*">
<img id="preview" alt="">
<p id="fileName">No image chosen.</p>

<label>Strategy</label>
<select id="m">
<option value="adaptive">Adaptive</option>
<option value="light">Light only</option>
<option value="heavy">Heavy only</option>
</select>

<label>Resources</label>
<select id="p">
<option value="available">Available (simulated)</option>
<option value="constrained">Constrained (simulated)</option>
<option value="live">Live CPU/RAM</option>
</select>

<label>Confidence threshold (%)</label>
<input id="t" type="number" min="0" max="100" value="62.5">

<p class="note">
Adjustable experimental threshold for object models.
</p>

<button id="run">Run Inference</button>

<pre id="r">Choose a cat, dog, car, bird or another common object.</pre>
</section>

<section>
<h2>Model Information</h2>
<p>Lightweight Model: MobileNetV2</p>
<p>Heavyweight Model: ResNet50</p>
<p>Dataset: ImageNet - 1000 categories</p>
<p>Both models are pretrained. Unfamiliar objects and logos may be misclassified. Object-mode accuracy has not been evaluated in this project.</p>
</section>
</main>

<script>
const $=i=>document.getElementById(i);
let uploaded=null;

$('choose').onclick=()=>$('f').click();

$('f').onchange=()=>{
 const f=$('f').files[0];
 uploaded=null;
 $('run').disabled=true;

 if(!f||f.size>5*1024*1024){
 $('r').textContent='Choose an image under 5 MB.';
 return;
 }

 const reader=new FileReader();
 reader.onload=()=>{
 uploaded=reader.result;
 $('preview').src=uploaded;
 $('fileName').textContent=f.name;
 $('run').disabled=false;
 $('r').textContent='Image ready.';
 };
 reader.readAsDataURL(f);
};

$('run').onclick=async()=>{
 if(!uploaded){
 $('r').textContent='Choose an image first.';
 return;
 }

 $('run').disabled=true;
 $('r').textContent='Running AI models... First use may download model weights.';

 try{
 const res=await fetch('/predict',{
 method:'POST',
 headers:{'Content-Type':'application/json'},
 body:JSON.stringify({
 image:uploaded,
 mode:$('m').value,
 profile:$('p').value,
 threshold:Number($('t').value)
 })
 });

 const r=await res.json();
 if(!res.ok)throw Error(r.error);

 $('r').textContent=
 'Predicted object: '+r.top[0].label+
 '\nModel: '+r.model+
 '\nConfidence: '+r.top[0].confidence+'%'+
 '\nLight confidence: '+(r.light_confidence===null?'N/A':r.light_confidence+'%')+
 '\nPolicy CPU: '+r.cpu+'%'+
 '\nPolicy RAM: '+r.ram+' MiB'+
 '\nActual process memory: '+r.rss+' MiB'+
 '\nModel execution: '+r.inference_ms+' ms'+
 '\nTotal request: '+r.total_ms+' ms'+
 '\nDecision: '+r.reason+
 '\n\nTop predictions:\n'+
 r.top.map(x=>x.label+' - '+x.confidence+'%').join('\n');

 }catch(e){
 $('r').textContent='Error: '+e.message;
 }finally{
 $('run').disabled=false;
 }
};
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        b = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length",0))
            if not 0<n<8000000:
                raise ValueError("Image too large.")
            result = predict(json.loads(self.rfile.read(n)))
            status = 200
        except Exception as e:
            result = {"error":str(e)}
            status = 400

        b = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(b)

if __name__=="__main__":
    server = HTTPServer(("127.0.0.1",8002),Handler)
    print("General object lab: http://127.0.0.1:8002",flush=True)
    Timer(1,lambda:webbrowser.open("http://127.0.0.1:8002")).start()
    server.serve_forever()
