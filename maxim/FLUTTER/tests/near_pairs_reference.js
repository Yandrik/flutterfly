// Frozen v0.25 reference for exact observational regression.
function nearPairs(points,grid,radius=1.4){const n=Math.max(2,Math.floor(grid/radius)),bins=new Map(),wrap=(x,m)=>((x%m)+m)%m,key=p=>`${p.slot}:${p.born}:${p.founder}`,delta=(x,y)=>wrap(y-x+grid/2,grid)-grid/2;
 const bin=p=>[Math.min(n-1,Math.floor(wrap(p.x,grid)*n/grid)),Math.min(n-1,Math.floor(wrap(p.y,grid)*n/grid))];
 for(const p of points){const [x,y]=bin(p),k=y*n+x;if(!bins.has(k))bins.set(k,[]);bins.get(k).push(p);}const pairs=new Map();
 for(const p of points){const [x,y]=bin(p),a=key(p),candidates=[],seen=new Set();for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){const id=wrap(y+dy,n)*n+wrap(x+dx,n);if(seen.has(id))continue;seen.add(id);const cell=bins.get(id)||[],step=Math.max(1,Math.ceil(cell.length/32));for(let k=0;k<cell.length;k+=step){const q=cell[k],b=key(q);if(a===b)continue;const u=delta(p.x,q.x),v=delta(p.y,q.y),d=u*u+v*v;if(d<=radius*radius)candidates.push([d,b]);}}candidates.sort((a,b)=>a[0]-b[0]||a[1].localeCompare(b[1]));for(const [,b] of candidates.slice(0,4)){const edge=a<b?[a,b]:[b,a];pairs.set(edge.join('|'),edge);}}return pairs;}
module.exports=nearPairs;
