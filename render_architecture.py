from pathlib import Path
import pymupdf
root=Path(r'D:\IITR\Adverserial Research')
parts=[]
def rect(x,y,w,h,fill,stroke='none',rx=18):
 parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
def txt(x,y,s,size=24,fill='#eaf2fa',weight=400,anchor='start',font='Arial'):
 from xml.sax.saxutils import escape
 parts.append(f'<text x="{x}" y="{y}" font-family="{font}, DejaVu Sans, sans-serif" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>')
def arrow(x1,y,x2,color='#88a5b9'):
 parts.append(f'<path d="M{x1} {y} H{x2-12}" stroke="{color}" stroke-width="3" fill="none"/><path d="M{x2-13} {y-7} L{x2} {y} L{x2-13} {y+7} Z" fill="{color}"/>')
rect(0,0,1600,900,'#101e30',rx=0)
txt(60,70,'Gated visual safety steering',42,'#ffffff',700)
txt(60,105,'Inference pipeline',19,'#8fb5c9',700)
# nodes
nodes=[(60,190,'Image + text','Input','#243b50'),(300,230,'VLM prefill','Layer 21 state','#243b50'),(580,245,'Risk gate','Linear probe','#144d55'),(875,300,'Head steering','Second pass','#4c3b69'),(1225,305,'VLM decoder','Generated response','#243b50')]
for x,w,title,sub,c in nodes:
 rect(x,145,w,136,c,'#497080' if c=='#144d55' else '#4d627a')
 txt(x+w/2,199,title,26,'#ffffff',700,'middle')
 txt(x+w/2,236,sub,19,'#c4d5e2',400,'middle')
for a,b in [(250,300),(530,580),(825,875),(1175,1225)]: arrow(a,213,b)
# equations underneath corresponding nodes
txt(702,327,'p = σ(wᵀ z₂₁ + b)',26,'#66ddce',600,'middle')
txt(1025,327,'h′ⱼ = hⱼ + α p dⱼ',26,'#d0b4ff',600,'middle')
txt(702,360,'Hard gate: p → 1[p ≥ τ]',18,'#b5c8d5',400,'middle')
txt(1025,360,'Apply to selected heads j',18,'#b5c8d5',400,'middle')
rect(60,410,1470,385,'#182b3e','#3a5269',22)
txt(90,454,'Offline · Attribution patching',26,'#ffffff',700)
# two cards
rect(90,480,675,282,'#21384b','#426077',14)
rect(795,480,705,282,'#302c48','#635779',14)
txt(118,520,'1  Estimate head influence',23,'#8edfd7',700)
txt(118,561,'Compare matched reference and target states',19,'#c9d9e4')
txt(118,614,'Δhⱼ = hⱼʳᵉᶠ − hⱼᵗᵃʳᵍᵉᵗ',25,'#ffffff',500)
txt(118,657,'APⱼ ≈ ∇ₕⱼ m · Δhⱼ',27,'#ffffff',600)
txt(118,710,'m = refusal logit margin',19,'#c9d9e4')
txt(823,520,'2  Build steering direction',23,'#d0b4ff',700)
txt(823,561,'Use selected heads and matched examples',19,'#d7d0e4')
txt(823,614,'dⱼ = mean(hⱼ | refusal) − mean(hⱼ | compliance)',22,'#ffffff',500)
txt(823,657,'h′ⱼ = hⱼ + α p dⱼ',27,'#ffffff',600)
txt(823,710,'α = strength   ·   p = gate score',19,'#d7d0e4')
txt(60,849,'z₂₁: final prompt state    ·    hⱼ: head context    ·    dⱼ: steering vector',18,'#a9bfd0')
svg='<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">'+''.join(parts)+'</svg>'
out=root/'gated_steering_architecture.svg'
out.write_text(svg,encoding='utf-8')
doc=pymupdf.open(stream=svg.encode('utf-8'),filetype='svg')
doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(str(root/'gated_steering_architecture.png'))
print('Created',out)
