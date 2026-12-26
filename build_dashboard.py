"""Generate dashboard/index.html — interactive, plain-English, offline."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
m = json.loads((ROOT / "outputs/metrics.json").read_text())
df = pd.read_csv(ROOT / "data/PYPL.csv", parse_dates=["Date"]).sort_values("Date")
fc = pd.read_csv(ROOT / "outputs/forecast_30d.csv", parse_dates=["date"])

history = [[d.strftime("%Y-%m-%d"), round(c, 2)]
           for d, c in zip(df.Date, df.Close)]
forecast = [[d.strftime("%Y-%m-%d"), round(f, 2), round(lo, 2), round(hi, 2)]
            for d, f, lo, hi in zip(fc.date, fc.forecast_close,
                                    fc.lower_95, fc.upper_95)]
payload = json.dumps({"history": history, "forecast": forecast,
                      "metrics": m})

html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PayPal (PYPL) Forecast — Explained Simply</title>
<style>
:root{--bg:#0f172a;--card:#1e293b;--ink:#f1f5f9;--mut:#94a3b8;--acc:#38bdf8;
--good:#34d399;--warn:#fbbf24;--bad:#f87171}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
background:var(--bg);color:var(--ink);line-height:1.55}
.wrap{max-width:1080px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:clamp(26px,4vw,40px);margin:8px 0 4px}
.sub{color:var(--mut);max-width:720px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:20px 0}
.card{background:var(--card);border:1px solid #334155;border-radius:16px;padding:18px}
.card .label{color:var(--mut);font-size:13px;text-transform:uppercase;letter-spacing:.06em}
.card .big{font-size:32px;font-weight:700;margin:4px 0}
.card p{color:var(--mut);margin:4px 0 0;font-size:14px}
button{background:#334155;color:var(--ink);border:0;border-radius:999px;
padding:8px 16px;cursor:pointer;font-size:14px;margin-right:8px}
button.on{background:var(--acc);color:#082f49;font-weight:700}
canvas{width:100%;height:360px;display:block}
.bar-row{display:grid;grid-template-columns:170px 1fr 70px;gap:10px;align-items:center;margin:8px 0;font-size:14px}
.bar{height:16px;background:#334155;border-radius:8px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--acc)}
input[type=range]{width:100%}
.small{color:var(--mut);font-size:14px}
.verdict{border-left:4px solid var(--warn)}
details{background:var(--card);border:1px solid #334155;border-radius:12px;
padding:12px 16px;margin:8px 0}
summary{cursor:pointer;font-weight:600}
a{color:var(--acc)}
</style></head><body><div class="wrap">
<p class="small">FINTECH FORECASTING · BY PRANSHU SHRIVASTAVA · DATA: KAGGLE PYPL DATASET</p>
<h1>PayPal's share price, forecast — in plain English</h1>
<p class="sub">We taught several computer models (including AI neural networks)
to guess PayPal's next share price using 10+ years of history, then checked
their guesses honestly against reality. Here is what they can — and cannot — do.</p>

<div class="grid" id="cards"></div>

<div class="card">
<h2>📈 The price story &amp; the next 30 trading days</h2>
<p class="small">Pick a time window. The dotted part is the model's guess for
the future; the shaded band is the "likely range" — wider means less certain.</p>
<p>
<button data-range="252">Last 1 year</button>
<button data-range="1260">Last 5 years</button>
<button data-range="99999" class="on">All time (2015–2026)</button>
<button id="toggleFc" class="on">Forecast: ON</button>
</p>
<canvas id="chart" width="1000" height="360"></canvas>
<p class="small" id="chartNote"></p>
</div>

<div class="grid">
<div class="card"><h2>🏆 Which guessing method worked best?</h2>
<p class="small">We tested each method on the last year of trading days it had
never seen. Shorter bar = guesses were closer. "Naive" just guesses
<em>tomorrow = today</em> — surprisingly hard to beat.</p>
<div id="bars"></div></div>

<div class="card"><h2>💰 What if I invested…?</h2>
<p class="small">Move the slider. This uses the model's 30-day guess — it is
an illustration, <strong>not financial advice</strong>. The likely range shows
how wrong it could be.</p>
<p class="big" id="amtLabel">$1,000</p>
<input type="range" id="amt" min="100" max="10000" step="100" value="1000">
<p id="amtOut"></p></div>
</div>

<div class="card verdict"><h2>🧭 The honest verdict</h2>
<p><strong>Tomorrow's price:</strong> models guess slightly better than
"no change", but calling up-vs-down is basically a coin flip (~50%).</p>
<p><strong>Price in 30 days:</strong> no model beat the simple guess.
Anyone promising certainty here is selling something.</p>
<p><strong>Risk (how bumpy the ride will be):</strong> this is where AI
genuinely helps — about 18% more accurate than the standard method.
Bumpiness comes in waves, so it can be forecast. That is useful for
planning, even when price direction is not.</p></div>

<h2>📖 Words we used, translated</h2>
<details><summary>Forecast</summary><p>An educated guess about the future,
made by a computer that studied the past.</p></details>
<details><summary>Volatility ("bumpiness")</summary><p>How much the price jumps
around each day. High volatility = big swings, more risk.</p></details>
<details><summary>MAPE (average % error)</summary><p>On average, the guess was
off by this percentage. 1.6% on a $53 share is roughly 85 cents.</p></details>
<details><summary>Walk-forward testing</summary><p>We only ever let the model
guess days it had not seen yet — like a real exam, no peeking at answers.</p></details>
<details><summary>Neural network (AI)</summary><p>A model loosely inspired by
the brain that learns patterns from examples. Powerful, but not magic —
here it did not beat simpler methods.</p></details>

<p class="small">Built by Pranshu Shrivastava, Senior Data Analyst ·
<a href="https://github.com/pranshushrivastava10/paypal-fintech-forecasting-ml">GitHub repo</a> ·
<a href="https://www.kaggle.com/code/pranshushrivas/paypal-fintech-forecasting-with-ml-and-ai">Kaggle notebook</a> ·
Data: Kaggle PYPL dataset (CC BY-SA 4.0), 2015–2026. Not investment advice.</p>
</div>
<script>
const D = __PAYLOAD__;
const hist = D.history, fc = D.forecast, M = D.metrics;
const last = hist[hist.length-1], fEnd = fc[fc.length-1];
const chg = (fEnd[1]/last[1]-1)*100;
document.getElementById('cards').innerHTML = [
 ['Latest price ('+last[0]+')', '$'+last[1].toFixed(2),
  'PayPal once traded at $'+M.summary.max_close.toFixed(0)+' ('+M.summary.max_close_date+').'],
 ['Model guess in 30 trading days', '$'+fEnd[1].toFixed(2),
  'That is '+(chg>=0?'+':'')+chg.toFixed(1)+'% from today — but read the range below.'],
 ['Likely range (95%)', '$'+fEnd[2].toFixed(0)+' – $'+fEnd[3].toFixed(0),
  'The honest answer: the price will probably land somewhere in here. Wide = uncertain.'],
 ['Best next-day guesser', 'Random Forest',
  'Average error '+M.next_day['Random Forest']['MAPE_%'].toFixed(2)+'% vs '+
  M.next_day['Naive (no change)']['MAPE_%'].toFixed(2)+'% for guessing "no change".']
].map(c=>'<div class="card"><div class="label">'+c[0]+'</div><div class="big">'+
 c[1]+'</div><p>'+c[2]+'</p></div>').join('');

let range = 99999, showFc = true;
const cv = document.getElementById('chart'), ctx = cv.getContext('2d');
function draw(){
  const data = hist.slice(-range);
  const pts = data.map(p=>p[1]);
  const fpts = showFc ? fc.map(p=>p[1]) : [];
  const lo = showFc ? fc.map(p=>p[2]) : [], hi = showFc ? fc.map(p=>p[3]) : [];
  const all = pts.concat(fpts, lo, hi);
  let mn = Math.min(...all), mx = Math.max(...all);
  const pad = (mx-mn)*0.08; mn-=pad; mx+=pad;
  const W=cv.width,H=cv.height,L=56,R=14,T=14,B=30;
  const n = pts.length + fpts.length;
  const X=i=>L+(W-L-R)*i/(n-1), Y=v=>T+(H-T-B)*(1-(v-mn)/(mx-mn));
  ctx.clearRect(0,0,W,H); ctx.font='12px system-ui'; ctx.fillStyle='#94a3b8';
  for(let g=0;g<=4;g++){const v=mn+(mx-mn)*g/4,y=Y(v);
    ctx.strokeStyle='#334155';ctx.beginPath();ctx.moveTo(L,y);ctx.lineTo(W-R,y);ctx.stroke();
    ctx.fillText('$'+v.toFixed(0),6,y+4);}
  if(showFc){ctx.beginPath();
    fc.forEach((p,i)=>{const x=X(pts.length+i);i?ctx.lineTo(x,Y(p[3])):ctx.moveTo(x,Y(p[3]));});
    [...fc].reverse().forEach((p,i)=>ctx.lineTo(X(pts.length+fc.length-1-i),Y(p[2])));
    ctx.closePath();ctx.fillStyle='rgba(56,189,248,.18)';ctx.fill();}
  ctx.beginPath();pts.forEach((v,i)=>i?ctx.lineTo(X(i),Y(v)):ctx.moveTo(X(i),Y(v)));
  ctx.strokeStyle='#f1f5f9';ctx.lineWidth=2;ctx.stroke();
  if(showFc){ctx.beginPath();ctx.setLineDash([6,4]);
    ctx.moveTo(X(pts.length-1),Y(pts[pts.length-1]));
    fpts.forEach((v,i)=>ctx.lineTo(X(pts.length+i),Y(v)));
    ctx.strokeStyle='#38bdf8';ctx.stroke();ctx.setLineDash([]);}
  ctx.fillStyle='#94a3b8';
  ctx.fillText(data[0][0],L,H-8);
  const endLabel = showFc?fc[fc.length-1][0]:data[data.length-1][0];
  ctx.fillText(endLabel,W-R-70,H-8);
  document.getElementById('chartNote').textContent =
    'Showing '+data.length+' trading days'+(showFc?' plus a 30-day forecast (dotted) with its likely range (shaded).':'.');
}
document.querySelectorAll('[data-range]').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('[data-range]').forEach(x=>x.classList.remove('on'));
  b.classList.add('on'); range=+b.dataset.range; draw();});
document.getElementById('toggleFc').onclick=e=>{
  showFc=!showFc; e.target.textContent='Forecast: '+(showFc?'ON':'OFF');
  e.target.classList.toggle('on',showFc); draw();};
draw();

const nd = Object.entries(M.next_day).sort((a,b)=>a[1]['MAPE_%']-b[1]['MAPE_%']);
const maxM = Math.max(...nd.map(x=>x[1]['MAPE_%']));
document.getElementById('bars').innerHTML = nd.map(([name,v])=>
 '<div class="bar-row"><span>'+name+'</span><div class="bar"><i style="width:'+
 (v['MAPE_%']/maxM*100)+'%"></i></div><span>'+v['MAPE_%'].toFixed(2)+'% off</span></div>'
).join('') + '<p class="small">ETS (a classic trend method) failed badly because PayPal tends to bounce back rather than trend forever.</p>';

const amt=document.getElementById('amt');
function invest(){const a=+amt.value;
  document.getElementById('amtLabel').textContent='$'+a.toLocaleString();
  const mid=a*fEnd[1]/last[1], lo=a*fEnd[2]/last[1], hi=a*fEnd[3]/last[1];
  document.getElementById('amtOut').innerHTML=
   'Model guess in 30 trading days: <strong>$'+mid.toFixed(0)+'</strong><br>'+
   'Likely range: <strong>$'+lo.toFixed(0)+' – $'+hi.toFixed(0)+'</strong><br>'+
   '<span class="small">Notice the range includes losing money. That is the point.</span>';}
amt.oninput=invest; invest();
</script></body></html>
"""

out = ROOT / "dashboard"
out.mkdir(exist_ok=True)
(out / "index.html").write_text(html.replace("__PAYLOAD__", payload))
print("dashboard written", (out / "index.html").stat().st_size, "bytes")
