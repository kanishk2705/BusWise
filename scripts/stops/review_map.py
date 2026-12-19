"""Map and charts for review_p1_stops.py. Official GTFS stops are black; GPS-derived places are coloured."""

import json
import os

import numpy as np

DCOL = {1: "#2A6F97", 2: "#E09F3E", 3: "#9E2A2B", 4: "#6A4C93", 5: "#8A8A8A", 6: "#B8C4CC"}
SHORT = {1: "1 retain unchanged", 2: "2 suspected duplicate", 3: "3 proposed coordinate correction", 4: "4 opposite-direction stop",
         5: "5 ambiguous", 6: "6 insufficient evidence"}

HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BusWise Phase 1.2C: P1 stop review map</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
 body{margin:0;font:13px/1.4 system-ui,-apple-system,Segoe UI,sans-serif;display:flex;height:100vh;color:#222}
 #side{width:380px;overflow:auto;border-right:1px solid #ddd;padding:10px;box-sizing:border-box}
 #map{flex:1}
 h1{font-size:15px;margin:0 0 6px}
 .c{padding:6px;border-bottom:1px solid #eee;cursor:pointer}.c:hover{background:#f5f5f5}.c.on{background:#eef4fa}
 .tag{display:inline-block;padding:0 5px;border-radius:3px;color:#fff;font-size:11px;margin-right:4px}
 #detail{background:#fafafa;border:1px solid #ddd;padding:8px;margin:8px 0;display:none}
 select{width:100%;margin:4px 0 8px}
 .lg span{display:inline-block;width:10px;height:10px;margin-right:4px;vertical-align:middle}
</style></head><body>
<div id="side"><h1>P1 official-stop review (Phase 1.2C)</h1>
<div>__N__ cases. Proposed decisions only: nothing has been changed in the stop inventory.</div>
<select id="f"><option value="">All decisions</option>__OPTS__</select>
<div class="lg"><div>&#10005; official stop (black: this case, grey: nearby); arrows: timetable direction</div>
<div><span style="background:#2A6F97;border-radius:50%"></span>GPS possible passenger stop &nbsp;<span style="background:#B8C4CC;border-radius:50%"></span>other GPS stopping (arrows: bus approach)</div>
<div><span style="background:#9E2A2B"></span>proposed location (not applied) &nbsp; thin lines: official route paths of the stop</div></div>
<div id="detail"></div><div id="list"></div></div>
<div id="map"></div>
<script>
const D=__DATA__, COL=__COL__, SH=__SHORT__;
const map=L.map('map',{preferCanvas:true}).setView([28.63,77.15],11);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:20,maxNativeZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
const overview=L.layerGroup().addTo(map), focus=L.layerGroup().addTo(map);
function arrow(lat,lon,h,m,col,w){if(h===null||h===undefined)return null;const r=Math.PI/180,k=111320*Math.cos(lat*r);
 const e=[lat+m*Math.cos(h*r)/110540,lon+m*Math.sin(h*r)/k];const g=[];
 for(const a of[150,-150]){g.push([e[0]+0.35*m*Math.cos((h+a)*r)/110540,e[1]+0.35*m*Math.sin((h+a)*r)/k]);}
 return L.polyline([[lat,lon],e,g[0],e,g[1]],{color:col,weight:w||2});}
function xmark(lat,lon,col,sz){return L.marker([lat,lon],{icon:L.divIcon({className:'',html:'<div style="color:'+col+';font:bold '+sz+'px sans-serif;transform:translate(-50%,-50%)">&#10005;</div>'})});}
function show(c){focus.clearLayers();document.querySelectorAll('.c').forEach(e=>e.classList.toggle('on',e.dataset.id===c.id));
 for(const ln of c.lines)L.polyline(ln,{color:'#7a7a7a',weight:1.5,opacity:.6}).addTo(focus);
 for(const o of c.others){const col=o[0]===c.rel?'#E09F3E':'#888';xmark(o[2],o[3],col,15).bindTooltip(o[0]+' '+o[1]+' ('+o[5]+(o[6]?', opposite partner':'')+')').addTo(focus);
  for(const h of o[4]){const a=arrow(o[2],o[3],h,18,col,1.5);if(a)a.addTo(focus);}}
 for(const q of c.cands){const col=q[3]==='possible passenger stop'?'#2A6F97':'#B8C4CC';
  L.circleMarker([q[1],q[2]],{radius:q[9]?8:5,color:q[9]?'#000':col,weight:q[9]?2:1,fillColor:col,fillOpacity:.9}).bindTooltip(q[0]+': '+q[3]+'<br>'+q[6]+' events, '+q[7]+' buses, '+q[5]+' days'+(q[8]?'<br>eligible for this stop':'')+(q[9]?'<br><b>evidence candidate</b>':'')).addTo(focus);
  const a=arrow(q[1],q[2],q[4],14,col,2);if(a)a.addTo(focus);}
 const s=c.stop;xmark(s[2],s[3],'#000',22).bindTooltip(s[0]+' '+s[1]).addTo(focus);for(const h of s[4]){const a=arrow(s[2],s[3],h,28,'#000',3);if(a)a.addTo(focus);}
 if(c.prop){L.circleMarker(c.prop,{radius:9,color:'#9E2A2B',weight:3,fill:false}).bindTooltip('proposed location (not applied)').addTo(focus);
  L.polyline([[s[2],s[3]],c.prop],{color:'#9E2A2B',dashArray:'4 4',weight:2}).addTo(focus);}
 map.setView([s[2],s[3]],18);
 const d=document.getElementById('detail');d.style.display='block';
 d.innerHTML='<b>'+c.id+' &middot; '+c.type+'</b><br>Stop '+s[0]+' <b>'+s[1]+'</b> ('+s[5]+' timetable trips)<br><span class="tag" style="background:'+COL[c.dec]+'">'+SH[c.dec]+'</span><br>'+c.why+'<br><a target="_blank" href="https://www.openstreetmap.org/?mlat='+s[2]+'&mlon='+s[3]+'#map=19/'+s[2]+'/'+s[3]+'">open in OpenStreetMap</a>';}
function list(){const f=document.getElementById('f').value;const el=document.getElementById('list');el.innerHTML='';overview.clearLayers();
 for(const c of D){if(f&&String(c.dec)!==f)continue;
  const m=L.circleMarker([c.stop[2],c.stop[3]],{radius:5,color:COL[c.dec],fillColor:COL[c.dec],fillOpacity:.8}).on('click',()=>show(c)).bindTooltip(c.id+' '+c.stop[1]);m.addTo(overview);
  const div=document.createElement('div');div.className='c';div.dataset.id=c.id;
  div.innerHTML='<span class="tag" style="background:'+COL[c.dec]+'">'+c.dec+'</span><b>'+c.id+'</b> '+c.stop[1]+'<br><small>'+c.type+' &middot; score '+c.p+'</small>';
  div.onclick=()=>show(c);el.appendChild(div);}}
document.getElementById('f').onchange=list;list();
</script></body></html>"""


def build(cases, rev, dec_df, cl, cand, out):
    counts = rev.decision_code.value_counts()
    opts = "".join(f'<option value="{k}">{SHORT[k]} ({counts.get(k, 0)} cases)</option>' for k in sorted(SHORT))
    html = (HTML.replace("__DATA__", json.dumps(cases, separators=(",", ":"), default=lambda v: None if v != v else v))
            .replace("__COL__", json.dumps(DCOL)).replace("__SHORT__", json.dumps(SHORT))
            .replace("__N__", str(len(cases))).replace("__OPTS__", opts))
    open(os.path.join(out, "p1_review_map.html"), "w").write(html)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    cdir = os.path.join(out, "charts")
    asp = 1 / np.cos(np.radians(28.6))

    # 1. overview: where the cases are, and decisions by case type
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.55})
    ax = axs[0]
    ax.scatter(cl.lon, cl.lat, s=0.3, c="#D9D9D9", lw=0)
    for k in sorted(SHORT):
        r = rev[rev.decision_code == k]
        if len(r):
            ll = cl.set_index("gtfs_stop_id").loc[r.gtfs_stop_id]
            ax.scatter(ll.lon, ll.lat, s=9, c=DCOL[k], lw=0.3, edgecolors="white", zorder=3)
    ax.set_xlim(76.84, 77.36); ax.set_ylim(28.40, 28.88); ax.set_aspect(asp)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"The {len(rev)} P1 cases (grey: all official stops)")
    ax = axs[1]
    types = ["potentially misplaced official stop", "ambiguous match", "suspected duplicate stop"]
    left = np.zeros(len(types))
    for k in sorted(SHORT):
        v = np.array([((rev.case_type == t) & (rev.decision_code == k)).sum() for t in types])
        ax.barh(range(len(types)), v, left=left, color=DCOL[k], label=SHORT[k])
        for i, (l, n) in enumerate(zip(left, v)):
            if n >= 12:
                ax.text(l + n / 2, i, str(n), ha="center", va="center", fontsize=7, color="white" if k in (1, 3, 4, 5) else "black")
        left += v
    ax.set_yticks(range(len(types))); ax.set_yticklabels(["misplaced?", "ambiguous", "duplicate?"])
    ax.invert_yaxis(); ax.set_xlabel("Cases")
    ax.set_title("Proposed decision by case type")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
    fig.savefig(os.path.join(cdir, "01_p1_cases_overview.png")); plt.close(fig)

    # 2. the highest-impact proposed corrections and ambiguous cases, as local panels
    def panel(ax, c, half=170):
        s = c["stop"]
        lat0, lon0 = s[2], s[3]
        kx, ky = 111320 * np.cos(np.radians(28.6)), 110540
        rel = lambda la, lo: ((lo - lon0) * kx, (la - lat0) * ky)
        for ln in c["lines"]:
            p = np.array(ln)
            x, y = rel(p[:, 0], p[:, 1])
            ax.plot(x, y, color="#CFCFCF", lw=1, zorder=1)
        for q in c["cands"]:
            x, y = rel(q[1], q[2])
            if abs(x) > half or abs(y) > half:
                continue
            col = "#2A6F97" if q[3] == "possible passenger stop" else "#B8C4CC"
            ax.scatter([x], [y], s=60 if q[9] else 18, c=col, edgecolors="black" if q[9] else "none", lw=1.2, zorder=3)
            if q[4] is not None:
                h = np.radians(q[4])
                ax.annotate("", xy=(x + 14 * np.sin(h), y + 14 * np.cos(h)), xytext=(x, y), arrowprops=dict(arrowstyle="->", color=col, lw=1), zorder=3)
        for o in c["others"]:
            x, y = rel(o[2], o[3])
            if abs(x) > half or abs(y) > half:
                continue
            ax.scatter([x], [y], marker="x", s=30, c="#777777", lw=1.2, zorder=4)
            for h in o[4]:
                h = np.radians(h)
                ax.annotate("", xy=(x + 16 * np.sin(h), y + 16 * np.cos(h)), xytext=(x, y), arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8), zorder=4)
        ax.scatter([0], [0], marker="x", s=70, c="black", lw=2, zorder=5)
        for h in s[4]:
            h = np.radians(h)
            ax.annotate("", xy=(24 * np.sin(h), 24 * np.cos(h)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="black", lw=1.5), zorder=5)
        if c["prop"]:
            x, y = rel(*c["prop"])
            ax.scatter([x], [y], marker="o", s=150, facecolors="none", edgecolors="#9E2A2B", lw=2, zorder=6)
            ax.plot([0, x], [0, y], color="#9E2A2B", ls="--", lw=1, zorder=2)
        ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect(1)
        ax.set_title(f"{c['id']} \u00b7 stop {s[0]} \u00b7 {s[5]} trips\n{s[1][:26]}\n{SHORT[c['dec']]}", fontsize=7)
        ax.tick_params(labelsize=7)

    legend = [Line2D([], [], marker="x", ls="", color="black", label="official stop under review (arrow: timetable direction)"),
              Line2D([], [], marker="x", ls="", color="#777777", label="other official stop"),
              Line2D([], [], marker="o", ls="", color="#2A6F97", label="GPS: possible passenger stop (arrow: approach)"),
              Line2D([], [], marker="o", ls="", color="#B8C4CC", label="GPS: other stopping behaviour"),
              Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="#9E2A2B", label="proposed location (not applied)"),
              Line2D([], [], color="#CFCFCF", label="official route paths of the stop")]
    bycase = {c["id"]: c for c in cases}
    for fname, sel in [("02_proposed_corrections_top6.png", rev[rev.decision_code == 3]),
                       ("03_ambiguous_and_duplicate_top6.png", rev[rev.decision_code.isin([2, 5])])]:
        top = sel.sort_values("priority_score", ascending=False).head(6)
        if not len(top):
            continue
        fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.6), gridspec_kw={"hspace": 0.6, "wspace": 0.4})
        for ax, cid in zip(axs.flat, top.case_id):
            panel(ax, bycase[cid])
        for ax in axs.flat[len(top):]:
            ax.axis("off")
        for ax in axs[1]:
            ax.set_xlabel("metres east", fontsize=7)
        for ax in axs[:, 0]:
            ax.set_ylabel("metres north", fontsize=7)
        fig.legend(handles=legend, frameon=False, fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        fig.savefig(os.path.join(cdir, fname)); plt.close(fig)
