import app
import webbrowser
from threading import Timer
from http.server import HTTPServer

app.HTML = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>AWARE-Edge Upload Lab</title>

<style>
*{box-sizing:border-box}
body{margin:0;font:16px system-ui;color:#16323f;background:#edf4f3}
header{background:#102d3a;color:white;padding:26px 6%}
main{max-width:950px;margin:24px auto;padding:16px}
section{padding:24px;background:white;border-radius:12px;margin-bottom:16px}
label{display:block;font-weight:650;margin:12px 0 5px}
input,select,button{padding:10px;font:inherit;border:1px solid #b3c9c8;border-radius:7px}
button{background:#087e74;color:white;cursor:pointer;margin-top:15px}
canvas,img{width:160px;height:160px;object-fit:contain;image-rendering:pixelated;margin:12px 0}
pre{white-space:pre-wrap;font:16px/1.65 system-ui}
</style>

</head>
<body>

<header>
<h1>AWARE-Edge</h1>
Adaptive Resource-Aware AI - Image Upload
</header>

<main>

<section>
<h2>Image Classification</h2>
    <button type="button"
    id="browseImage"
    onclick="document.getElementById('f').click()"
    style="background:#087e74;color:white;padding:14px 24px;font-size:18px;font-weight:bold">
    CHOOSE IMAGE FILE
    </button>
    

<label>Test Sample</label>
<select id="s"></select>

<canvas id="c" width="8" height="8"></canvas>

<label for="f">Upload your handwritten digit (0-9)</label>
<input type="file" id="f" accept="image/*" hidden>

<img id="preview" alt="Uploaded image" style="display:none">

<p>Use a clear image of a single handwritten digit.</p>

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

<label>Confidence Threshold (%)</label>
<input id="t" type="number" min="0" max="100" step=".5">

<br>

<button id="b">Run Inference</button>

<pre id="r">Choose a test image or upload a digit.</pre>

</section>

<section>
<h2>Model Performance Comparison</h2>
<pre id="v"></pre>
</section>

</main>

<script>

const $=id=>document.getElementById(id);

let data,uploaded=null;

function draw(){

    const a=data.samples.find(x=>x.id==$('s').value);
    const c=$('c').getContext('2d');

    a.pixels.forEach((v,i)=>{

        c.fillStyle='rgb('+[v,v,v].join(',')+')';

        c.fillRect(i%8,Math.floor(i/8),1,1);

    });
}

async function init(){

    data=await(await fetch('/meta')).json();

    for(const a of data.samples){

        let o=document.createElement('option');
        o.value=a.id;
        o.textContent=a.name;

        $('s').append(o);
    }

    $('t').value=(data.threshold*100).toFixed(1);

    $('v').textContent=

        'Lightweight accuracy: '+data.stats.light+'%\n'+
        'Heavyweight accuracy: '+data.stats.heavy+'%\n'+
        'Adaptive accuracy: '+data.stats.adaptive+'%\n'+
        'Heavy model calls: '+data.stats.heavy_calls+'/360';

    draw();
}


$('s').onchange=()=>{

    uploaded=null;
    $('f').value='';

    $('preview').style.display='none';
    $('c').style.display='block';

    draw();
};


$('f').onchange=()=>{

    const file=$('f').files[0];
    uploaded=null;

    if(!file){
        $('preview').style.display='none';
        $('c').style.display='block';
        return;
    }

    if(file.size>5*1024*1024){

        $('r').textContent='Choose a file under 5 MB.';
        return;
    }

    const reader=new FileReader();

    reader.onload=()=>{

        uploaded=reader.result;

        $('preview').src=uploaded;
        $('preview').style.display='block';
        $('c').style.display='none';

        $('r').textContent='Image ready. Click Run Inference.';
    };

    reader.readAsDataURL(file);
};


$('b').onclick=async()=>{

    $('b').disabled=true;

    $('r').textContent='Classifying...';

    try{

        let d={
            mode:$('m').value,
            profile:$('p').value,
            threshold:Number($('t').value)/100
        };

        let res=uploaded?await fetch('/upload',{

            method:'POST',

            headers:{'Content-Type':'application/json'},

            body:JSON.stringify({...d,image:uploaded})

        }):await fetch('/predict?'+new URLSearchParams({

            i:$('s').value,
            mode:d.mode,
            profile:d.profile,
            t:d.threshold

        }));

        let r=await res.json();

        if(!res.ok)throw Error(r.error||'Prediction failed');

        $('r').textContent=

            'Predicted digit: '+r.prediction+'\n'+
            'Actual: '+(uploaded?'Unknown':r.actual)+'\n'+
            'Model: '+r.model+'\n'+
            'Confidence: '+r.confidence+'%\n'+
            'CPU: '+r.cpu+'%\n'+
            'Available RAM: '+r.ram+' MiB\n'+
            'Memory: '+r.rss+' MiB\n'+
            'Latency: '+r.latency+' ms\n'+
            'Decision: '+r.reason;

    }catch(e){

        $('r').textContent='Error: '+e.message;

    }finally{

        $('b').disabled=false;

    }
};

init();

</script>

</body>
</html>
"""

# AWARE_HILL_CLIMBING_PANEL_V1

info = app.search_info

search_panel = f"""

<section style="border-left:4px solid #087e74;background:#edf8f5">

<h2>AI Search Algorithm: Hill Climbing</h2>

<p><b>Optimized confidence threshold:</b>
{info["threshold"]*100:.1f}%</p>

<p><b>Validation accuracy:</b>
{info["validation_accuracy"]*100:.2f}%</p>

<p><b>Heavy model usage on validation:</b>
{info["validation_heavy_rate"]*100:.2f}%</p>

<p><b>Search states evaluated:</b>
{info["evaluated_states"]} / {info["total_states"]}</p>

<p>Objective = validation accuracy - 0.02 x heavy model usage.</p>

<p>The algorithm explores neighboring thresholds and moves only when utility improves.</p>

<pre>Search paths (%): {info["paths_percent"]}</pre>

</section>
"""

app.HTML = app.HTML.replace(
    "</main>",
    search_panel+"</main>",
    1
)


if not hasattr(app.Handler,"do_POST"):
    raise RuntimeError("Upload backend is not installed.")

server=HTTPServer(("127.0.0.1",8001),app.Handler)

print("NEW UPLOAD DASHBOARD: http://127.0.0.1:8001",flush=True)

Timer(
    1,
    lambda:webbrowser.open("http://127.0.0.1:8001")
).start()

server.serve_forever()

