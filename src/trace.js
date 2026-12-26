if (document.getElementById('ranges')) {
const el=id=>document.getElementById(id)
const gpu=!!el('compute')
function read(id){
 const arr=JSON.parse(el(id).value)
 if(!Array.isArray(arr)||arr.length>12||!arr.every(p=>Array.isArray(p)&&p.length===2&&p.every(n=>Number.isSafeInteger(n)&&Math.abs(n)<=99999)&&p[0]<=p[1])) throw Error()
 return arr.sort((x,y)=>x[0]-y[0])
}
function mergeSteps(a){
 const out=[]
 return a.map(([l,r])=>{
  const last=out.at(-1), fresh=!last||l>last[1]
  if(fresh)out.push([l,r])
  else last[1]=Math.max(last[1],r)
  return {l,r,text:'['+l+', '+r+'] '+(fresh?'starts a new group.':'joins the last group. Keep the farther end.'),bars:structuredClone(out),answer:JSON.stringify(out)}
 })
}
function sweep(a,b){
 const events=new Map()
 for(const [k,list] of [a,b].entries())for(const [l,r] of list){
  for(const [time,delta] of [[l,1],[r,-1]]){
   if(!events.has(time))events.set(time,[0,0])
   events.get(time)[k]+=delta
  }
 }
 const steps=[],bars=[]
 let c=0,p=0,total=0,l
 for(const r of [...events.keys()].sort((x,y)=>x-y)){
  if(l!==undefined){
   const add=c&&!p?r-l:0
   total+=add
   if(add)bars.push([l,r])
   steps.push({l,r,text:'['+l+', '+r+') · Transfers: '+c+' · Compute: '+p+' · Add '+add+' ms',bars:[...bars],answer:total+' ms'})
  }
  const [dc,dp]=events.get(r)
  c+=dc;p+=dp;l=r
 }
 return steps
}
let steps,index,rows
function paint(){
 const s=steps[index]
 const lanes=[...rows,[gpu?'Exposed':'Merged',s.bars,'#ffdc42']]
 const ticks=rows.flatMap(row=>row[1].flat())
 const min=Math.min(...ticks),max=Math.max(...ticks)
 const x=n=>110+460*(n-min)/(max-min||1)
 let y=35
 let svg=''
 for(const [label,spans,color] of lanes){
  svg+='<text x="0" y="'+(y+5)+'" fill="'+color+'">'+label+'</text>'
  for(const [l,r] of spans){
   if(!gpu||r>l)svg+='<rect rx="3" x="'+x(l)+'" y="'+(y-8)+'" width="'+Math.max(3,x(r)-x(l))+'" height="16" fill="'+color+'"/>'
   y+=24
  }
  y+=spans.length?14:38
 }
 if(ticks.length){
  svg='<rect fill="#ffffff19" x="'+x(s.l)+'" y="8" width="'+Math.max(2,x(s.r)-x(s.l))+'" height="'+(y-14)+'"/>'+svg
  for(const n of new Set([min,max]))svg+='<text fill="white" text-anchor="middle" x="'+x(n)+'" y="'+(y+10)+'">'+n+'</text>'
 }
 el('trace').innerHTML='<svg role="img" aria-label="Current timeline" viewBox="0 0 610 '+(y+25)+'">'+svg+'</svg><p>'+s.text+'</p><output>'+(index===steps.length-1?'Result':'So far')+' · '+s.answer+'</output>'
 el('step').textContent=(index+1)+' / '+steps.length
 el('prev').disabled=index===0
 el('next').disabled=index===steps.length-1
}
function run(){
 try{
  const a=read('ranges'),b=gpu?read('compute'):[]
  rows=[[gpu?'Comms':'Input',a,'#ae9aff']]
  if(gpu)rows.push(['Compute',b,'#23e9ef'])
  steps=gpu?sweep(a,b):mergeSteps(a)
  if(!steps.length)steps.push({l:0,r:0,text:'No interval to process.',answer:gpu?'0 ms':'[]',bars:[]})
  index=0;paint()
 }catch{
  el('trace').textContent='Check the input. Use up to 12 ordered pairs of integers from −99999 to 99999, like [[1,4],[3,6]].'
  el('step').textContent=''
  el('prev').disabled=el('next').disabled=true
 }
}
el('prev').onclick=()=>{index--;paint()}
el('next').onclick=()=>{index++;paint()}
el('run').onclick=run
el('reset').onclick=()=>{for(const field of document.querySelectorAll('.lab input'))field.value=field.defaultValue;run()}
for(const field of document.querySelectorAll('.lab input'))field.oninput=()=>{el('trace').textContent='Run the example to update the timeline.';el('step').textContent='';el('prev').disabled=el('next').disabled=true}
run()
}
