/* Pure observation utilities. No simulation state is modified. */
(function(root){
'use strict';
function histogram(points,key){const h=new Map();for(const p of points)h.set(p[key],(h.get(p[key])||0)+1);return [...h].sort((a,b)=>b[1]-a[1]||a[0]-b[0]);}
function lineageDistance(a,b){const x=new Map(a),y=new Map(b),nx=a.reduce((s,p)=>s+p[1],0),ny=b.reduce((s,p)=>s+p[1],0);if(!nx||!ny)return nx===ny?0:1;let d=0;for(const k of new Set([...x.keys(),...y.keys()]))d+=Math.abs((x.get(k)||0)/nx-(y.get(k)||0)/ny);return d/2;}
function components(counts,m,threshold,minCells=12){const seen=new Uint8Array(m*m),groups=[];for(let i=0;i<counts.length;i++){if(seen[i]||counts[i]<threshold)continue;const bins=[i];seen[i]=1;let mass=0;for(let k=0;k<bins.length;k++){const j=bins[k],x=j%m,y=Math.floor(j/m);mass+=counts[j];for(const q of [y*m+(x+1)%m,y*m+(x+m-1)%m,((y+1)%m)*m+x,((y+m-1)%m)*m+x]){if(!seen[q]&&counts[q]>=threshold){seen[q]=1;bins.push(q);}}}if(bins.length>=2&&mass>=minCells)groups.push({bins,mass});}return groups.sort((a,b)=>b.mass-a.mass||a.bins[0]-b.bins[0]);}
function randomCounts(n,m,seed){let x=(seed>>>0)||1;const c=new Uint32Array(m*m);for(let i=0;i<n;i++){x^=x<<13;x^=x>>>17;x^=x<<5;c[Math.floor((x>>>0)/4294967296*c.length)]++;}return c;}
// Same deterministic random null for every world with identical n,m,threshold.
// Bounded LRU: no change to the reference samples or returned metric.
const nullCache=new Map();
function uniformNull(n,m,threshold){const key=`${n}:${m}:${threshold}`;if(nullCache.has(key)){const v=nullCache.get(key);nullCache.delete(key);nullCache.set(key,v);return v;}let value=0;for(const seed of [101,202,303])value+=components(randomCounts(n,m,seed),m,threshold).reduce((s,g)=>s+g.mass,0)/Math.max(1,n)/3;nullCache.set(key,value);if(nullCache.size>128)nullCache.delete(nullCache.keys().next().value);return value;}
function analyze(points,grid,prev=null,tick=0,options={}){
 const m=Math.min(64,Math.max(4,Math.floor(grid/2))),n=points.length,mean=n/(m*m),threshold=Math.max(3,Math.ceil(mean+2*Math.sqrt(mean))),counts=new Uint32Array(m*m),pointBins=new Uint32Array(n);
 for(let i=0;i<n;i++){const p=points[i],x=Math.min(m-1,Math.max(0,Math.floor(p.x/grid*m))),y=Math.min(m-1,Math.max(0,Math.floor(p.y/grid*m)));pointBins[i]=y*m+x;counts[pointBins[i]]++;}
 const groups=components(counts,m,threshold),owners=new Int32Array(m*m).fill(-1);groups.forEach((g,j)=>{g.members=new Set();g.founders=new Map();g.sx=0;g.sy=0;g.speed=0;g.cx=0;g.cy=0;g.dx=0;g.dy=0;for(const b of g.bins)owners[b]=j;});
 for(let i=0;i<n;i++){const j=owners[pointBins[i]];if(j<0)continue;const p=points[i],g=groups[j];g.members.add(p.slot+':'+p.born);g.founders.set(p.founder,(g.founders.get(p.founder)||0)+1);g.sx+=p.vx;g.sy+=p.vy;g.speed+=Math.hypot(p.vx,p.vy);const ax=2*Math.PI*p.x/grid,ay=2*Math.PI*p.y/grid;g.cx+=Math.cos(ax);g.dx+=Math.sin(ax);g.cy+=Math.cos(ay);g.dy+=Math.sin(ay);}
 let next=prev?.next||1;const old=prev?.groups||[],oldOwner=new Map();old.forEach((g,i)=>{for(const k of g.members)oldOwner.set(k,i);});const matches=[];
 groups.forEach((g,i)=>{const tally=new Map();for(const k of g.members){const j=oldOwner.get(k);if(j!==undefined)tally.set(j,(tally.get(j)||0)+1);}for(const [j,v] of tally){const score=v/(g.members.size+old[j].members.size-v);if(score>=.25)matches.push({i,j,score});}});
 matches.sort((a,b)=>b.score-a.score||a.i-b.i||a.j-b.j);const used=new Set(),assigned=new Set();for(const {i,j,score} of matches){if(used.has(j)||assigned.has(i))continue;const g=groups[i],o=old[j];g.id=o.id;g.first=o.first;g.observations=o.observations+1;g.overlap=score;used.add(j);assigned.add(i);}
 for(const g of groups){if(g.id===undefined){g.id=next++;g.first=tick;g.observations=1;g.overlap=0;}g.duration=tick-g.first;g.polarization=g.speed?Math.hypot(g.sx,g.sy)/g.speed:0;g.meanSpeed=g.speed/g.mass;g.dominance=Array.from(g.founders.values()).reduce((a,b)=>Math.max(a,b),0)/g.mass;g.x=((Math.atan2(g.dx,g.cx)/(2*Math.PI)+1)%1)*grid;g.y=((Math.atan2(g.dy,g.cy)/(2*Math.PI)+1)%1)*grid;}
 const fraction=groups.reduce((s,g)=>s+g.mass,0)/Math.max(1,n);const nullFraction=options.nullReference===false?null:uniformNull(n,m,threshold);
 const vm=Math.max(1,Math.floor(grid/4)),occupied=new Set();for(const p of points)occupied.add(Math.floor(((p.y%grid+grid)%grid)*vm/grid)*vm+Math.floor(((p.x%grid+grid)%grid)*vm/grid));const voidFraction=1-occupied.size/(vm*vm),voidNull=n===0?1:(1-1/(vm*vm))**n;
 return {m,threshold,groups,next,fraction,nullFraction,voidFraction,voidNull,founders:histogram(points,'founder'),generations:histogram(points,'generation'),tick,population:n};
}
function smoothDensity(arr,n){const out=new Float32Array(n*n);for(let y=0;y<n;y++)for(let x=0;x<n;x++){let s=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++)s+=(dx===0?2:1)*(dy===0?2:1)*arr[((y+dy+n)%n)*n+(x+dx+n)%n];out[y*n+x]=s/16;}return out;}
// Bounded nearest-neighbor sampling for the optional observational overlay. No physics.
function nearPairs(points,grid,radius=1.4){
 // Observation-only SoA/CSR spatial bins. Stable cell order and original per-bin
 // subsampling are preserved, including tie-breaking and toroidal seams.
 const n=Math.max(2,Math.floor(grid/radius)),size=n*n,N=points.length;
 const wrap=(x,m)=>((x%m)+m)%m,delta=(x,y)=>wrap(y-x+grid/2,grid)-grid/2;
 const key=new Array(N),xs=new Float64Array(N),ys=new Float64Array(N),binOf=new Float64Array(N);
 // Huge grids or tiny arbitrary radii use sparse bins instead of allocating a dense table.
 const dense=size<=Math.max(65536,N*8)&&size<=4194304;
 const bins=dense?null:new Map(),counts=dense?new Uint32Array(size+1):null;
 for(let i=0;i<N;i++){const p=points[i],x=Math.min(n-1,Math.floor(wrap(p.x,grid)*n/grid)),y=Math.min(n-1,Math.floor(wrap(p.y,grid)*n/grid)),b=y*n+x;
   key[i]=`${p.slot}:${p.born}:${p.founder}`;xs[i]=p.x;ys[i]=p.y;binOf[i]=b;
   if(dense)counts[b+1]++;else{let a=bins.get(b);if(!a){a=[];bins.set(b,a);}a.push(i);}
 }
 let indices=null;
 if(dense){for(let i=1;i<counts.length;i++)counts[i]+=counts[i-1];const write=counts.slice(0,-1);indices=new Uint32Array(N);for(let i=0;i<N;i++)indices[write[binOf[i]]++]=i;}
 const pairs=new Map(),neighborCache=new Map(),r2=radius*radius;
 for(let i=0;i<N;i++){
   const home=binOf[i],a=key[i],x=home%n,y=Math.floor(home/n),candidates=[];let neighbors=neighborCache.get(home);
   if(!neighbors){neighbors=[];for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){const id=wrap(y+dy,n)*n+wrap(x+dx,n);if(neighbors.includes(id))continue;if(dense?counts[id+1]!==counts[id]:bins.has(id))neighbors.push(id);}neighborCache.set(home,neighbors);}
   for(const id of neighbors){const cell=dense?indices:bins.get(id),start=dense?counts[id]:0,end=dense?counts[id+1]:cell.length,step=Math.max(1,Math.ceil((end-start)/32));
     for(let k=start;k<end;k+=step){const j=cell[k],b=key[j];if(a===b)continue;const u=delta(xs[i],xs[j]),v=delta(ys[i],ys[j]),d=u*u+v*v;if(d<=r2)candidates.push([d,b]);}
   }
   candidates.sort((a,b)=>a[0]-b[0]||a[1].localeCompare(b[1]));for(let k=0;k<Math.min(4,candidates.length);k++){const b=candidates[k][1],edge=a<b?[a,b]:[b,a];pairs.set(edge.join('|'),edge);}
 }return pairs;
}
function cohesion(points,grid){const n=Math.max(1,Math.floor(grid/2)),count=new Uint32Array(n*n),sx=new Float32Array(n*n),sy=new Float32Array(n*n),speed=new Float32Array(n*n),out=new Map();const wrap=(x,m)=>((x%m)+m)%m,bin=p=>Math.min(n-1,Math.floor(wrap(p.x,grid)*n/grid))+Math.min(n-1,Math.floor(wrap(p.y,grid)*n/grid))*n;
 for(const p of points){let j=bin(p);count[j]++;sx[j]+=p.vx;sy[j]+=p.vy;speed[j]+=Math.hypot(p.vx,p.vy);}
 const cache=new Map();for(const p of points){const j=bin(p);let c=cache.get(j);if(!c){let a=0,b=0,v=0,k=0,seen=new Set();for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){let q=wrap(Math.floor(j/n)+dy,n)*n+wrap(j%n+dx,n);if(seen.has(q))continue;seen.add(q);a+=sx[q];b+=sy[q];v+=speed[q];k+=count[q];}const order=v>1e-6?Math.min(1,Math.hypot(a,b)/v):0,quality=k>=4?order*Math.min(1,(k-1)/12):0,t=Math.max(0,(quality-.6)/.4),s=Math.min(1,quality/.6);c=[.32+.16*s+.37*t,.39+.39*s+.05*t,.44+.27*s-.38*t];cache.set(j,c);}out.set(`${p.slot}:${p.born}:${p.founder}`,c);}return out;
}
// Observational identity statistics from canonical analysis snapshots (all 16 lanes).
// Pair distance via sum of squares; O(16N), not all-pairs enumeration.
function identityStats(points,grid,hidden){
 const d=16,m=Math.max(1,Math.floor(grid/4)),global=new Float64Array(d),bins=new Map();let n=0,sq=0,active=0;
 for(const p of points){if(!(Array.isArray(p.hidden)||ArrayBuffer.isView(p.hidden))||p.hidden.length<hidden+d)continue;let norm=0,valid=true;for(let j=0;j<d;j++)if(!Number.isFinite(p.hidden[hidden+j]))valid=false;if(!valid)continue;
  const wrap=v=>((v%grid)+grid)%grid,b=Math.floor(wrap(p.y)*m/grid)*m+Math.floor(wrap(p.x)*m/grid);let a=bins.get(b);if(!a){a={n:0,sq:0,sum:new Float64Array(d)};bins.set(b,a);}a.n++;n++;
  for(let j=0;j<d;j++){const v=p.hidden[hidden+j]/1000;norm+=v*v;global[j]+=v;a.sum[j]+=v;}sq+=norm;a.sq+=norm;if(norm/d>=.01)active++;
 }
 if(!n)return null;
 const sumsq=a=>a.reduce((s,v)=>s+v*v,0),variance=Math.max(0,(sq/n-sumsq(global)/(n*n))/d),pairs=n*(n-1)/2;
 let localPairs=0,localSS=0;for(const a of bins.values())if(a.n>1){localPairs+=a.n*(a.n-1)/2;localSS+=Math.max(0,a.n*a.sq-sumsq(a.sum));}
 const globalDistance=pairs?Math.sqrt(Math.max(0,n*sq-sumsq(global))/(pairs*d)):null,localDistance=localPairs?Math.sqrt(localSS/(localPairs*d)):null;
 return {n,rms:Math.sqrt(sq/(n*d)),spread:Math.sqrt(variance),active:active/n,globalDistance,localDistance,localPairs,ratio:globalDistance>1e-8&&localDistance!==null?localDistance/globalDistance:null,binWidth:grid/m};
}
// On-demand diagnostics. Occupancy uses exact positions, not rendered splats.
function seamStats(points,resources,grid,width=2){
 if(!Number.isInteger(grid)||grid<4)throw Error('Invalid grid');
 const w=Math.min(grid/4,Math.max(1,width)),wrap=x=>((x%grid)+grid)%grid;
 let x=0,y=0;for(const p of points){const px=wrap(p.x),py=wrap(p.y);if(px<w||px>=grid-w)x++;if(py<w||py>=grid-w)y++;}
 const expected=points.length*2*w/grid;
 const result={width:w,population:points.length,expected,xCount:x,yCount:y,xRatio:expected?x/expected:null,yRatio:expected?y/expected:null};
 if(resources?.length===grid*grid){let crossX=0,crossY=0,innerX=0,innerY=0;
  for(let j=0;j<grid;j++)for(let i=0;i<grid;i++){const a=resources[j*grid+i];const dx=Math.abs(a-resources[j*grid+(i+1)%grid]);const dy=Math.abs(a-resources[((j+1)%grid)*grid+i]);if(i===grid-1)crossX+=dx;else innerX+=dx;if(j===grid-1)crossY+=dy;else innerY+=dy;}
  result.resourceX={seam:crossX/grid,interior:innerX/(grid*(grid-1))};result.resourceY={seam:crossY/grid,interior:innerY/(grid*(grid-1))};
 }
 return result;
}
// Split candidates: two observed components share surviving members of one
// previous component. This is not a verified reproduction/fission event.
function splitCandidates(previous,current){
 if(!previous||!current||current.tick<=previous.tick)return [];
 const owners=new Map();current.groups.forEach((g,i)=>{for(const k of g.members)owners.set(k,i);});
 const result=[];for(const old of previous.groups){const overlaps=new Map();for(const k of old.members){const i=owners.get(k);if(i!==undefined)overlaps.set(i,(overlaps.get(i)||0)+1);}
  const children=[...overlaps].filter(([i,n])=>n>=6&&n/old.members.size>=.20&&n/current.groups[i].members.size>=.25).map(([i,n])=>({id:current.groups[i].id,shared:n}));
  if(children.length>=2)result.push({parent:old.id,children,fromTick:previous.tick,toTick:current.tick});
 }return result;
}
const api={histogram,lineageDistance,components,analyze,smoothDensity,nearPairs,cohesion,identityStats,seamStats,splitCandidates};if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.FlutterMorphology=api;
})(typeof globalThis!=='undefined'?globalThis:this);

