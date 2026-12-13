"""Restricted immutable private cohorts, not general copy-on-write.
No mutation, immigration or weight intervention. Canonical slot history retained.
Only an isolated candidate: native exactness and performance gates required.
"""
def once(s,a,b):
    if s.count(a)!=1: raise ValueError(f'dedup anchor count {s.count(a)}: {a[:80]}')
    return s.replace(a,b,1)

def shader(s):
    s=once(s,'const BANK_SIZE: u32 = 0u;','const BANK_SIZE: u32 = 0u;\nconst CLONE_GROUPS: u32 = 0u;')
    s=once(s,'if BANK_SIZE == 0u {return id;}','if CLONE_GROUPS>0u {return cells[id].founder;}\n    if BANK_SIZE == 0u {return id;}')
    return once(s,'if BANK_SIZE > 0u {return;}','if BANK_SIZE > 0u || CLONE_GROUPS>0u {return;}')

def host(s):
    s=once(s,'    fn device_genomes(&self) -> u32 {','''    fn clone_groups(&self) -> u32 {
        if self.controller_mode==0 && self.genome_groups>0 && self.genome_groups<=self.initial
            && self.genome_groups<self.cap && self.founder_mode==0 && self.params(0).mutation_rate==0.0
            && self.trait_mutation==0.0 && self.immigration_period==0 && self.perturb!="weight" {
            self.genome_groups
        } else {0}
    }
    fn device_genomes(&self) -> u32 {
        if self.clone_groups()>0 {return self.clone_groups()+1;}''')
    s=once(s,'.replace("// ECOLOGY_FUNCTIONS", include_str!("ecology.wgsl"))','.replace("// ECOLOGY_FUNCTIONS", include_str!("ecology.wgsl"))\n            .replace("const CLONE_GROUPS: u32 = 0u;", &format!("const CLONE_GROUPS: u32 = {}u;",self.clone_groups()))')
    s=once(s,'    live_bind: wgpu::BindGroup,\n}', '''    live_bind: wgpu::BindGroup,
    clone_layout: Option<(usize,usize,usize)>, // initial, gene bytes, physical cell bytes
}''')
    s=once(s,'        let genome_bytes = bytemuck::cast_slice::<f32, u8>(w);','''        let clone_groups=o.clone_groups() as usize;
        let pool=if clone_groups>0 {pack_clonal_genomes(c,w,o)} else {Vec::new()};
        let genome_bytes = bytemuck::cast_slice::<f32, u8>(if clone_groups>0 {&pool[..]} else {w});
        if clone_groups>0 {assert!(genome_bytes.len() as u64<=gpu.weight_shard_bytes,"clone pool must fit one shard");}''')
    s=once(s,'            live_bind,\n','            live_bind,\n            clone_layout: (clone_groups>0).then(|| (o.initial as usize,o.genome_stride()*4,o.cell_stride())),\n')
    s=once(s,'    fn read_genome_at(&self, offset: u64, size: u64) -> Vec<u8> {','''    fn read_genome_at(&self, offset: u64, size: u64) -> Vec<u8> {
        if let Some((initial,stride,cell_stride))=self.clone_layout {
            if size==0 {return Vec::new();}
            let start=offset as usize;let end=start+size as usize;
            let first=start/stride;let last=(end-1)/stride;
            let cells=self.gpu.read_at(&self.cells,(first*cell_stride) as u64,((last-first+1)*cell_stride) as u64);
            let pool=self.gpu.read(&self.weights[0],self.weights[0].size());
            let zero=pool.len()/stride-1;
            let mut out=Vec::with_capacity(size as usize);
            for slot in first..=last {
                let c=(slot-first)*cell_stride;
                let founder=u32::from_ne_bytes(cells[c+24..c+28].try_into().unwrap()) as usize;
                let born=u32::from_ne_bytes(cells[c+28..c+32].try_into().unwrap());
                let row=if slot<initial || born!=0 {assert!(founder<zero);founder} else {zero};
                let lo=start.max(slot*stride)-slot*stride;let hi=end.min((slot+1)*stride)-slot*stride;
                out.extend_from_slice(&pool[row*stride+lo..row*stride+hi]);
            }
            return out;
        }''')
    s=once(s,'    fn write_genome_at(&self, offset: u64, bytes: &[u8]) {','''    fn write_genome_at(&self, offset: u64, bytes: &[u8]) {
        assert!(self.clone_layout.is_none(),"immutable clone candidate forbids weight writes");''')
    s=once(s,'let n = o.device_genomes() as u64 * o.genome_stride() as u64 * 4;','let n = o.device_genomes().max(o.genome_slots()) as u64 * o.genome_stride() as u64 * 4;')
    s=once(s,'w.resize(o.device_genomes() as usize * o.genome_stride(), 0.);','w.resize(o.device_genomes().max(o.genome_slots()) as usize * o.genome_stride(), 0.);')
    s=once(s,'struct World {','''// Rebuild the immutable pool from every historical canonical row. A group's
// original founding slot can have been reused; never assume it still owns that group.
fn pack_clonal_genomes(c:&[Cell], w:&[f32], o:&Opt)->Vec<f32> {
    let groups=o.clone_groups() as usize;let stride=o.genome_stride();
    let mut pool=vec![0.0f32;(groups+1)*stride];let mut seen=vec![false;groups];
    for (slot,cell) in c.iter().enumerate() {
        let src=&w[slot*stride..(slot+1)*stride];
        if slot>=o.initial as usize && cell.born==0 {
            assert!(src.iter().all(|v|v.to_bits()==0),"uninitialized genome row is not zero");continue;
        }
        let row=cell.founder as usize;assert!(row<groups);
        let dst=&mut pool[row*stride..(row+1)*stride];
        if seen[row] {assert!(src.iter().zip(dst.iter()).all(|(a,b)|a.to_bits()==b.to_bits()),"nonidentical clone rows");}
        else {
            // Legacy trait arithmetic clamps to [-1,1] and can normalize signed zero.
            // Reject ambiguous zero traits and any nonfinite or out-of-range values.
            assert!(src.iter().all(|v|v.is_finite()));
            assert!(src[stride-4..].iter().all(|v|*v!=0.0 && (-1.0..=1.0).contains(v)),"clone traits not eligible");
            dst.copy_from_slice(src);seen[row]=true;
        }
    }
    pool
}
struct World {''')
    return s
