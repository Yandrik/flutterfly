/* Observation-only candidate labels. No control signals or evolutionary fitness. */
(function(root){
'use strict';
const key=p=>`${p.slot}:${p.born}:${p.founder}`;
function top(list,item,score,max=6){let i=list.findIndex(x=>x.score<score);if(i<0)i=list.length;if(i>=max)return;list.splice(i,0,{...item,score});if(list.length>max)list.pop();}
function classify(rows,tick,energyCap,speedCap,prev=null){
 const energy=new Map(),holders=[],rich=[],movers=[];
 for(const p of rows){const id=key(p),ratio=p.energy/energyCap,speed=Math.hypot(p.vx,p.vy);
  if(ratio>=.75){const old=prev?.energy.get(id),first=old?.first??tick,observations=(old?.observations??0)+1;energy.set(id,{first,observations});const item={slot:p.slot,born:p.born,founder:p.founder,x:p.x,y:p.y,energy:p.energy,speed,duration:tick-first,observations};top(rich,item,p.energy);if(observations>=2&&tick-first>=20)top(holders,item,p.energy);}
  if(speed>=.65*speedCap)top(movers,{slot:p.slot,born:p.born,founder:p.founder,x:p.x,y:p.y,energy:p.energy,speed},speed);
 }
 return {tick,energy,holders,rich,movers};
}
const api={classify};if(typeof module!=='undefined')module.exports=api;else root.FlutterDiscovery=api;
})(typeof globalThis!=='undefined'?globalThis:this);
