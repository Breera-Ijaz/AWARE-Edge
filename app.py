import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import json, time, webbrowser, threading
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np
import psutil
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# Softmax activation
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# Convolution layer
class Conv:
    def __init__(self, cin, cout, rng):
        self.w = (rng.standard_normal((3,3,cin,cout)) *
                  np.sqrt(2/(9*cin))).astype("float32")
        self.b = np.zeros(cout, "float32")

    def forward(self, x, training=False):
        p = np.pad(x, ((0,0),(1,1),(1,1),(0,0)))
        cols = np.lib.stride_tricks.sliding_window_view(
            p, (3,3), axis=(1,2)
        ).transpose(0,1,2,4,5,3)

        flat = np.ascontiguousarray(cols).reshape(
            -1, np.prod(self.w.shape[:3])
        )

        if training:
            self.cache = (x.shape, flat)

        return (flat @ self.w.reshape(-1,self.w.shape[-1])
                + self.b).reshape(*x.shape[:3], -1)

    def backward(self, d):
        shape, flat = self.cache
        d = d.reshape(-1, self.w.shape[-1])
        self.dw = (flat.T @ d).reshape(self.w.shape)
        self.db = d.sum(axis=0)

        dc = (d @ self.w.reshape(-1,self.w.shape[-1]).T
              ).reshape(*shape[:3],3,3,shape[-1])

        n,h,w,c = shape
        dx = np.zeros((n,h+2,w+2,c), "float32")

        for i in range(3):
            for j in range(3):
                dx[:,i:i+h,j:j+w,:] += dc[:,:,:,i,j,:]

        return dx[:,1:-1,1:-1,:]


# Fully connected layer
class Dense:
    def __init__(self, ni, no, rng):
        self.w = (rng.standard_normal((ni,no)) *
                  np.sqrt(2/ni)).astype("float32")
        self.b = np.zeros(no, "float32")

    def forward(self, x, training=False):
        if training:
            self.x = x
        return x @ self.w + self.b

    def backward(self, d):
        self.dw = self.x.T @ d
        self.db = d.sum(axis=0)
        return d @ self.w.T


class ReLU:
    def forward(self, x, training=False):
        if training:
            self.mask = x > 0
        return np.maximum(x, 0)

    def backward(self, d):
        return d * self.mask


class Pool:
    def forward(self, x, training=False):
        n,h,w,c = x.shape
        return x.reshape(n,h//2,2,w//2,2,c).mean(axis=(2,4))

    def backward(self, d):
        return d.repeat(2, axis=1).repeat(2, axis=2) * .25


class Flat:
    def forward(self, x, training=False):
        if training:
            self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, d):
        return d.reshape(self.shape)


# Light and heavy CNN architectures
class CNN:
    def __init__(self, kind, shape, seed=42):
        h,w,c = shape
        self.kind = kind
        self.shape = tuple(shape)
        r = np.random.default_rng(seed)

        if kind == "light":
            self.layers = [
                Conv(c,4,r),
                ReLU(),
                Pool(),
                Flat(),
                Dense((h//2)*(w//2)*4,10,r)
            ]
        else:
            self.layers = [
                Conv(c,12,r),
                ReLU(),
                Pool(),
                Conv(12,24,r),
                ReLU(),
                Pool(),
                Flat(),
                Dense((h//4)*(w//4)*24,64,r),
                ReLU(),
                Dense(64,10,r)
            ]

        self.trainable = [
            l for l in self.layers if hasattr(l,"w")
        ]

        self.params = [
            v for l in self.trainable for v in (l.w,l.b)
        ]

    def forward(self, x, training=False):
        for l in self.layers:
            x = l.forward(x, training)
        return softmax(x)

    def predict(self, x, batch=128):
        return np.concatenate([
            self.forward(x[i:i+batch])
            for i in range(0,len(x),batch)
        ])

    def train(self,x,y,xv,yv,epochs,batch=64,lr=.002,seed=42):
        r = np.random.default_rng(seed)
        m = [np.zeros_like(p) for p in self.params]
        v = [np.zeros_like(p) for p in self.params]
        t = 0
        best = -1
        best_params = None

        for ep in range(epochs):
            batches = np.array_split(
                r.permutation(len(x)),
                int(np.ceil(len(x)/batch))
            )

            for ids in batches:
                p = self.forward(x[ids], True)
                d = p.copy()
                d[np.arange(len(ids)),y[ids]] -= 1
                d /= len(ids)

                for l in reversed(self.layers):
                    d = l.backward(d)

                grads = [
                    g for l in self.trainable
                    for g in (l.dw,l.db)
                ]

                t += 1

                for i,(p,g) in enumerate(zip(self.params,grads)):
                    m[i] = .9*m[i] + .1*g
                    v[i] = .999*v[i] + .001*g*g

                    p -= lr*(m[i]/(1-.9**t))/(
                        np.sqrt(v[i]/(1-.999**t))+1e-8
                    )

            acc = float(
                (self.predict(xv).argmax(1)==yv).mean()
            )

            if acc > best:
                best = acc
                best_params = [p.copy() for p in self.params]

            print(
                f"{self.kind} epoch {ep+1}/{epochs}: "
                f"validation accuracy {acc:.1%}",
                flush=True
            )

        for p,b in zip(self.params,best_params):
            p[:] = b

    def save(self,path):
        np.savez_compressed(
            path,
            shape=self.shape,
            kind=self.kind,
            **{f"p{i}":p for i,p in enumerate(self.params)}
        )

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            net = cls(
                str(f["kind"]),
                tuple(int(v) for v in f["shape"])
            )

            for i,p in enumerate(net.params):
                p[:] = f[f"p{i}"]

            return net


# Dataset preparation
D = load_digits()
X = D.images[...,None].astype("float32") / 16
y = D.target

X,xt,y,yt = train_test_split(
    X,y,test_size=.2,stratify=y,random_state=42
)

X,xv,y,yv = train_test_split(
    X,y,test_size=.2,stratify=y,random_state=42
)

Path("models").mkdir(exist_ok=True)
models = {}

# Train and save both CNNs
for k,n in [("light",24),("heavy",35)]:
    f = Path("models") / (k+".npz")

    m = CNN.load(f) if f.exists() else CNN(k,(8,8,1))

    if not f.exists():
        m.train(X,y,xv,yv,n)
        m.save(f)

    models[k] = m


# Select confidence threshold using validation data
L,H = [models[k].predict(xv) for k in ("light","heavy")]


# AWARE_HILL_CLIMBING_V1

def hill_climbing_threshold(light_probs, heavy_probs, labels):

    # Search space: candidate confidence thresholds
    grid = np.arange(20)*0.025 + 0.50

    confidence = light_probs.max(axis=1)

    light_class = light_probs.argmax(axis=1)
    heavy_class = heavy_probs.argmax(axis=1)

    cache = {}

    # Evaluation function
    def evaluate(i):

        if i not in cache:

            escalate = confidence < grid[i]

            predicted = np.where(
                escalate, heavy_class, light_class
            )

            accuracy = float(
                (predicted == labels).mean()
            )

            heavy_rate = float(escalate.mean())

            utility = accuracy - 0.02 * heavy_rate

            cache[i] = (utility, accuracy, heavy_rate)

        return cache[i][0]

    best = None
    paths = []

    # Multi-start Hill Climbing
    for start in (0, 5, 10, 15, 19):

        current = start
        path = [current]

        evaluate(current)

        while True:

            # Generate neighboring states
            neighbors = [
                j for j in (current-1, current+1)
                if 0 <= j < len(grid)
            ]

            # Select the best neighboring state
            neighbor = max(neighbors, key=evaluate)

            # Stop at a local maximum
            if evaluate(neighbor) <= evaluate(current) + 1e-12:
                break

            current = neighbor
            path.append(current)

        paths.append([
            round(float(grid[j])*100,1)
            for j in path
        ])

        if best is None or evaluate(current) > evaluate(best):
            best = current

    utility, accuracy, heavy_rate = cache[best]

    return {
        "algorithm":"Multi-start Hill Climbing",
        "threshold":float(grid[best]),
        "validation_accuracy":accuracy,
        "validation_heavy_rate":heavy_rate,
        "utility":utility,
        "evaluated_states":len(cache),
        "total_states":len(grid),
        "paths_percent":paths
    }


search_info = hill_climbing_threshold(L, H, yv)

t = search_info["threshold"]

print("AI Local Search: Hill Climbing", flush=True)

print(
    "Selected threshold: {:.1f}%".format(t*100),
    flush=True
)

print(
    "Search paths:",
    search_info["paths_percent"],
    flush=True
)

Path("results").mkdir(exist_ok=True)

Path("results/hill_climbing.json").write_text(
    json.dumps(search_info,indent=2)
)


# Evaluate unseen test images
L,H = [models[k].predict(xt) for k in ("light","heavy")]

hard = int(L.max(1).argmin())
easy = int(L.max(1).argmax())

stats = {
    "light": float(round(100*(L.argmax(1)==yt).mean(),2)),
    "heavy": float(round(100*(H.argmax(1)==yt).mean(),2)),
    "adaptive": float(round(
        100*(np.where(L.max(1)<t,H.argmax(1),L.argmax(1))==yt
        ).mean(),2
    )),
    "heavy_calls": int((L.max(1)<t).sum())
}

Path("results").mkdir(exist_ok=True)
Path("results/accuracy.json").write_text(
    json.dumps(stats,indent=2)
)


# Resource-aware adaptive inference algorithm
def infer(i,mode,profile,threshold):

    cpu = psutil.cpu_percent()
    ram = psutil.virtual_memory().available / 1048576

    if profile == "available":
        cpu,ram = 25,512

    if profile == "constrained":
        cpu,ram = 95,8

    start = time.perf_counter()

    l = (
        models["light"].forward(xt[i:i+1])[0]
        if mode!="heavy" else None
    )

    heavy = mode=="heavy" or (
        mode=="adaptive"
        and l.max()<threshold
        and cpu<=75
        and ram>=64
    )

    p = models["heavy"].forward(xt[i:i+1])[0] if heavy else l

    reason = (
        "Heavy model selected" if heavy else
        ("Confidence high" if l.max()>=threshold else
         "Light model retained; low confidence")
    )

    return {
        "prediction":int(p.argmax()),
        "confidence":round(float(p.max()*100),2),
        "actual":int(yt[i]),
        "model":"Heavyweight CNN" if heavy else "Lightweight CNN",
        "cpu":cpu,
        "ram":round(ram,1),
        "rss":round(psutil.Process().memory_info().rss/1048576,2),
        "latency":round((time.perf_counter()-start)*1000,4),
        "reason":reason
    }


# Web dashboard
HTML = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>AWARE-Edge AI Lab</title>
<style>
*{box-sizing:border-box}
body{font:16px system-ui;margin:0;background:#eff5f4;color:#16323f}
header{background:#102d3a;color:white;padding:24px 5%}
main{max-width:1000px;margin:30px auto;padding:20px}
h1,h2{margin:0 0 12px}
section{background:white;padding:25px;border-radius:12px;margin-bottom:16px;box-shadow:0 3px 15px #102d3a12}
button,select,input{font:inherit;padding:10px;border-radius:7px;border:1px solid #b5c8c7;margin:5px}
button{background:#087e74;color:white;cursor:pointer}
canvas{width:144px;height:144px;image-rendering:pixelated;background:#000;display:block;margin:15px 0}
pre{font:16px system-ui;white-space:pre-wrap;line-height:1.7}
</style>
</head>
<body>
<header>
<h1>AWARE-Edge</h1>
Adaptive Resource-Aware AI
</header>
<main>
<section>
<h2>Image Classification</h2>
<select id="s"></select>
<canvas id="c" width="8" height="8"></canvas>

<label>Strategy
<select id="m">
<option value="adaptive">Adaptive</option>
<option value="light">Light only</option>
<option value="heavy">Heavy only</option>
</select>
</label>

<label>Resources
<select id="p">
<option value="available">Available (simulated)</option>
<option value="constrained">Constrained (simulated)</option>
<option value="live">Live CPU/RAM</option>
</select>
</label>

<label>Threshold %
<input id="t" type="number" min="0" max="100">
</label>

<button id="b">Run Inference</button>
<pre id="r">Choose a test image.</pre>
</section>

<section>
<h2>Model Performance Comparison</h2>
<p>Results on 360 unseen test images</p>
<pre id="v"></pre>
</section>
</main>

<script>
const $=id=>document.getElementById(id);
let data;

async function init(){
    data=await(await fetch('/meta')).json();

    for(let a of data.samples){
        let o=document.createElement('option');
        o.value=a.id;
        o.textContent=a.name;
        $('s').append(o);
    }

    $('t').value=data.threshold*100;

    $('v').textContent=
        'Lightweight accuracy: '+data.stats.light+'%\n'+
        'Heavyweight accuracy: '+data.stats.heavy+'%\n'+
        'Adaptive accuracy: '+data.stats.adaptive+'%\n'+
        'Heavy model calls: '+data.stats.heavy_calls+'/360';

    draw();
}

function draw(){
    let a=data.samples.find(x=>x.id==$('s').value);
    let c=$('c').getContext('2d');

    a.pixels.forEach((v,i)=>{
        c.fillStyle='rgb('+[v,v,v].join(',')+')';
        c.fillRect(i%8,Math.floor(i/8),1,1);
    });
}

$('s').onchange=draw;

$('b').onclick=async()=>{
    let u='/predict?i='+$('s').value+
          '&mode='+$('m').value+
          '&profile='+$('p').value+
          '&t='+$('t').value/100;

    let r=await(await fetch(u)).json();

    $('r').textContent=
        'Predicted digit: '+r.prediction+
        ' | Actual: '+r.actual+'\n'+
        'Selected model: '+r.model+'\n'+
        'Confidence: '+r.confidence+'%\n'+
        'CPU usage: '+r.cpu+'%\n'+
        'Available RAM: '+r.ram+' MiB\n'+
        'Process memory: '+r.rss+' MiB\n'+
        'Inference time: '+r.latency+' ms\n'+
        'Decision: '+r.reason;
};

init();
</script>
</body>
</html>
"""


# Local backend
class Handler(BaseHTTPRequestHandler):

    def do_GET(self):
        u = urlparse(self.path)

        if u.path == "/":
            body = HTML.encode()
            kind = "text/html"

        elif u.path == "/meta":
            ids = list(dict.fromkeys(
                [easy,hard]+[
                    int(np.where(yt==i)[0][0])
                    for i in range(10)
                ]
            ))

            body = json.dumps({
                "threshold":float(t),
                "stats":stats,
                "samples":[{
                    "id":i,
                    "name":(
                        "CLEAR " if i==easy else
                        "CHALLENGING " if i==hard else ""
                    )+"Digit "+str(yt[i]),
                    "pixels":(
                        xt[i].ravel()*255
                    ).astype(int).tolist()
                } for i in ids]
            }).encode()

            kind = "application/json"

        elif u.path == "/predict":
            q = parse_qs(u.query)

            body = json.dumps(infer(
                int(q["i"][0]),
                q["mode"][0],
                q["profile"][0],
                float(q["t"][0])
            )).encode()

            kind = "application/json"

        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type",kind)
        self.end_headers()
        self.wfile.write(body)



# AWARE_UPLOAD_V1

import base64, io
from PIL import Image, ImageOps


def uploaded_pixels(data):

    raw = base64.b64decode(
        data.split(",",1)[-1],
        validate=True
    )

    with Image.open(io.BytesIO(raw)) as im:

        if im.width * im.height > 20000000:
            raise ValueError("Image is too large.")

        im = ImageOps.exif_transpose(im).convert("L")
        a = np.asarray(im)

        edge = np.concatenate([
            a[0],a[-1],a[:,0],a[:,-1]
        ])

        if edge.mean() > 127:
            im = ImageOps.invert(im)

        im = ImageOps.autocontrast(im)

        box = im.point(
            lambda v: 255 if v > 45 else 0
        ).getbbox()

        if box is None:
            raise ValueError("No visible digit found.")

        im = ImageOps.contain(
            im.crop(box),
            (8,8),
            method=Image.Resampling.LANCZOS
        )

        canvas = Image.new("L",(8,8))

        canvas.paste(
            im,
            ((8-im.width)//2,(8-im.height)//2)
        )

        return np.asarray(
            canvas,dtype="float32"
        )[None,...,None]/255


def classify_upload(x,mode,profile,threshold):

    cpu = psutil.cpu_percent()
    ram = psutil.virtual_memory().available / 1048576

    if profile == "available":
        cpu,ram = 25,512

    elif profile == "constrained":
        cpu,ram = 95,8

    start = time.perf_counter()

    l = None if mode=="heavy" else models["light"].forward(x)[0]

    heavy = mode=="heavy" or (
        mode=="adaptive"
        and l.max()<threshold
        and cpu<=75
        and ram>=64
    )

    probs = models["heavy"].forward(x)[0] if heavy else l

    reason = (
        "Heavy model selected" if heavy else
        "Light model retained" if probs.max()<threshold else
        "Light model confidence meets threshold"
    )

    return {
        "prediction":int(probs.argmax()),
        "confidence":round(float(probs.max()*100),2),
        "model":"Heavyweight CNN" if heavy else "Lightweight CNN",
        "cpu":round(cpu,1),
        "ram":round(ram,1),
        "rss":round(psutil.Process().memory_info().rss/1048576,2),
        "latency":round((time.perf_counter()-start)*1000,4),
        "reason":reason
    }


HTML = HTML.replace("<label>Strategy", """
<div style="margin:16px 0">

<b>Upload your own handwritten digit (0-9)</b><br>

<input type="file" id="userImage"
accept="image/png,image/jpeg,image/webp">

<img id="userPreview" hidden
style="width:144px;height:144px;object-fit:contain;display:none;border:1px solid #ddd;border-radius:8px">

<p style="font-size:13px;color:#526D77">
Use one clear handwritten digit.
This model does not identify cats, dogs or other objects.
</p>

</div>
<label>Strategy""",1)


HTML = HTML.replace("</script>", r"""

let uploadedImage = null;
const oldInference = $('b').onclick;
const fileInput = $('userImage');
const preview = $('userPreview');

function resetUpload(){
    uploadedImage=null;
    fileInput.value='';
    preview.hidden=true;
    preview.style.display='none';
    $('c').style.display='block';
}

$('s').addEventListener('change',resetUpload);

fileInput.onchange=()=>{

    const f=fileInput.files[0];
    uploadedImage=null;

    if(!f){
        resetUpload();
        return;
    }

    if(f.size>5*1024*1024){
        resetUpload();
        $('r').textContent='Choose an image under 5 MB.';
        return;
    }

    const reader=new FileReader();

    reader.onload=()=>{
        uploadedImage=reader.result;
        preview.src=uploadedImage;
        preview.hidden=false;
        preview.style.display='block';
        $('c').style.display='none';
        $('r').textContent='Image ready. Click Run Inference.';
    };

    reader.onerror=()=>{
        $('r').textContent='Could not read image.';
    };

    reader.readAsDataURL(f);
};


$('b').onclick=async()=>{

    if(!uploadedImage)return oldInference();

    $('b').disabled=true;
    $('r').textContent='Classifying...';

    try{

        const res=await fetch('/upload',{

            method:'POST',

            headers:{'Content-Type':'application/json'},

            body:JSON.stringify({
                image:uploadedImage,
                mode:$('m').value,
                profile:$('p').value,
                threshold:Number($('t').value)/100
            })

        });

        const r=await res.json();

        if(!res.ok)throw Error(r.error);

        $('r').textContent=

            'Predicted digit: '+r.prediction+'\n'+
            'Actual label: Unknown (uploaded image)\n'+
            'Selected model: '+r.model+'\n'+
            'Confidence: '+r.confidence+'%\n'+
            'CPU usage: '+r.cpu+'%\n'+
            'Available RAM: '+r.ram+' MiB\n'+
            'Process memory: '+r.rss+' MiB\n'+
            'Inference time: '+r.latency+' ms\n'+
            'Decision: '+r.reason;

    }catch(e){

        $('r').textContent='Upload failed: '+e.message;

    }finally{

        $('b').disabled=false;

    }
};

</script>""",1)


class UploadHandler(Handler):

    def do_POST(self):

        if self.path != "/upload":
            self.send_error(404)
            return

        try:

            n = int(self.headers.get("Content-Length",0))

            if not 0<n<8000000:
                raise ValueError("Choose an image under 5 MB.")

            d = json.loads(self.rfile.read(n))

            mode,profile = d["mode"],d["profile"]
            threshold = float(d["threshold"])

            if mode not in ("light","heavy","adaptive"):
                raise ValueError("Invalid mode.")

            if profile not in ("available","constrained","live"):
                raise ValueError("Invalid resource profile.")

            if not 0<=threshold<=1:
                raise ValueError("Threshold must be between 0 and 100.")

            result = classify_upload(
                uploaded_pixels(d["image"]),
                mode,
                profile,
                threshold
            )

            status = 200

        except Exception as e:

            result = {"error":str(e)}
            status = 400

        body = json.dumps(result).encode()

        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(body)


Handler = UploadHandler

if __name__ == "__main__":

    print("AWARE-Edge Results:",stats)
    print("Dashboard: http://127.0.0.1:8000")

    server = HTTPServer(("127.0.0.1",8000),Handler)

    threading.Timer(
        1,
        lambda:webbrowser.open("http://127.0.0.1:8000")
    ).start()

    server.serve_forever()
