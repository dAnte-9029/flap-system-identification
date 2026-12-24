// Post hoc review from aggregate 1C tables only. Run with Node 18+ in a fresh output directory.
// node /path/to/review.mjs
import {readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'

function summarize(bandsText, stepsText) {
  // The published 1C tables have a simple numeric schema without quoted fields.
  const parse = s => {
    const [header,...lines] = s.trim().split(/\r?\n/)
    const names = header.split(',')
    const rows = new Map()
    for (const line of lines) {
      const v = line.split(',')
      const key = v.slice(1,5).join('/')
      if (v.length !== names.length || rows.has(key)) throw Error(key)
      rows.set(key,v.slice(-12).map(Number))
    }
    return [names.slice(-12),rows]
  }
  const [dates, rows] = parse(bandsText)
  const [other, pts] = parse(stepsText)
  if (dates.join()!==other.join() || rows.size!==3094 || pts.size!==11900) throw Error('schema')
  const mean = a=>a.reduce((s,x)=>s+x,0)/a.length
  const diff = (a,b)=>a.map((v,i)=>v-b[i])
  const folds = [[6,14,18,25],[11,15,23,27],[12,17,24,29]]
  const groups = folds.map(days=>days.map(day=>dates.indexOf('2026-09-'+String(day).padStart(2,'0'))))
  if (groups.flat().includes(-1)) throw Error('date')
  const read = (m,a,t,p) => (typeof p==='number'?pts:rows).get([m,a,t,p].join('/'))
  // One common set of paired day resamples. No refits or individual-window inference.
  let seed=20261224
  const draws=Uint8Array.from({length:50000*12},()=>{
    seed=(Math.imul(1664525,seed)+1013904223)>>>0
    return Math.floor(seed*12/4294967296)
  })
  function summarizeDays(d) {
    const mu=mean(d), sims=new Float64Array(draws.length/12)
    for(let j=0;j<draws.length;j++) sims[Math.floor(j/12)]+=d[draws[j]]/12
    sims.sort()
    const quantile=q=>{
      const k=(sims.length-1)*q,i=Math.floor(k)
      return sims[i]+(k-i)*(sims[i+1]-sims[i])
    }
    const omit=d.map(x=>(mu*12-x)/11)
    return [mu,quantile(.025),quantile(.975),d.filter(x=>x>0).length,
            ...groups.map(g=>mean(g.map(i=>d[i]))),Math.min(...omit),Math.max(...omit),...d]
  }
  const table=[['method','axis','conditioning','period','D','lo95','hi95','positive_days',
                'fold0','fold1','fold2','min11','max11',...dates].join(',')]
  const axes=['p','q','r','vx','vy','vD','xy'], methods=['ridge','rbf']
  for(const m of methods) for(const a of axes) for(const raw of [false,true]) {
    const get=(t,p)=>read(m,a,t,p)
    function delta(p) {
      const d=diff(get(raw?'BRL':'BL',p),get(raw?'BRH':'BH',p))
      const check=diff(get(raw?'GH':'VH',p),get(raw?'GL':'VL',p))
      if(!diff(d,check).every(x=>Math.abs(x)<2e-9)) throw Error('contrast')
      return d
    }
    for(const p of ['near','mid','far','far-near','first','second','second-first']) {
      const d=p.includes('-')?diff(...p.split('-').map(delta)):delta(p)
      if(!diff(d,delta(p)).every(x=>Math.abs(x)<2e-9)) throw Error('paired')
      table.push([m,a,raw?'BR':'B',p,...summarizeDays(d).map(x=>Number(x.toPrecision(10)))].join(','))
    }
  }
  const parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1210" viewBox="0 0 1200 1210" role="img">',
    '<title>Conditional MSE reductions at 50 prediction horizons given the raw history</title>',
    '<rect width="1200" height="1210" fill="white"/>',
    '<g font-family="Arial, Helvetica, sans-serif" fill="#152c43">']
  const label=(x,y,t,size=16,b=400,anchor='start')=>parts.push(
    `<text x="${x}" y="${y}" font-size="${size}" font-weight="${b}" text-anchor="${anchor}">${t}</text>`)
  function path(d,color,w,dash=false) {
    parts.push(`<path d="${d}" stroke="${color}" stroke-width="${w}" fill="none" stroke-linejoin="round"${dash?' stroke-dasharray="8 5"':''}/>`)
  }
  const colors=['#006d9c','#c05216']
  label(36,40,'What do explicit features add to raw motion history?',30,700)
  label(36,73,'Paired MSE reduction × 1,000',19,600)
  label(36,98,'Positive values indicate lower error.',16)
  for(const [i,t] of ['Aligned harmonics (H)','Level and trend (L)','Ridge','RBF ridge'].entries()){
    const x=[392,670,915,1043][i]
    path('M'+x+' 79h35',colors[i]||'#273749',3,i===3)
    label(x+42,85,t,17,500)
  }
  const specs=[
    ['p','Roll rate',-10,50,10],['q','Pitch rate',-10,50,10],
    ['r','Yaw rate',-2,6,2],['vD','Down velocity',-10,30,10],
    ['vx','Heading-axis velocity',-4,8,2],['vy','Lateral velocity',-12,12,4],
    ['xy','Horizontal sum  /  Ridge',-15,20,5],['xy','Horizontal sum  /  RBF ridge',-15,20,5]]
  for(const [i,[axis,title,lo,hi,step]] of specs.entries()){
    const x0=80+i%2*590,y0=160+Math.floor(i/2)*252,w=493,h=174
    const X=t=>+(x0+t*w/1000).toFixed(2), Y=v=>+(y0+h*(hi-v)/(hi-lo)).toFixed(2)
    label(x0,y0-15,String.fromCharCode(65+i)+'   '+(axis==='xy'?'':axis+'   ')+title,19,700)
    label(x0+w,y0-15,i<3?'(rad/s)²':'(m/s)²',16,400,'end')
    parts.push(`<rect x="${X(210)}" y="${y0}" width="${w*.30}" height="${h}" fill="#f1f5f8"/>`)
    for(let y=lo;y<=hi;y+=step) {
      path('M'+x0+' '+Y(y)+'h'+w,y===0?'#7e90a1':'#dbe4eb',y===0?1.6:1)
      label(x0-10,Y(y)+5,String(y),15,400,'end')
    }
    for(const t of [20,200,500,800,1000]){
      path('M'+X(t)+' '+Y(lo)+'v5','#8392a0',1)
      label(X(t),Y(lo)+23,t,15,400,'middle')
    }
    for(const [j,m] of methods.entries()) for(const [k,t] of ['GH','GL'].entries()){
      if(axis==='xy' && j!==i-6) continue
      const d=Array.from({length:50},(_,u)=>{
        const ms=(u+1)*20,val=1000*mean(read(m,axis,t,ms))
        if(!(val>=lo && val<=hi)) throw Error('axis range')
        return (u?'L':'M')+X(ms)+' '+Y(val)
      })
      path(d.join(' '),colors[k],2.6,axis!=='xy' && j===1)
    }
  }
  label(600,1154,'Prediction horizon (ms)',19,600,'middle')
  label(600,1189,'Shading marks 220–500 ms samples. Panels G and H separate the two estimators. Each curve uses 12 equally weighted dates.',16,400,'middle')
  parts.push('</g></svg>')
  return {csv:table.join('\n')+'\n',svg:parts.join('\n')+'\n'}
}

const read = part=>gunzipSync(readFileSync(new URL('../mission_p1_horizon_1c/A_'+part+'.csv.gz',import.meta.url))).toString('utf8')
const {csv,svg} = summarize(read('bands'), read('steps'))
writeFileSync('paired_choice.csv',csv,{flag:'wx'})
writeFileSync('history_effects.svg',svg,{flag:'wx'})
