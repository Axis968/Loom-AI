#!/usr/bin/env python3
"""Continue Nérial Dialogue B from the exact published Loom 0.6 flat weights."""
from __future__ import annotations
import argparse, hashlib, json, math, random, re, time, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CONTEXT=128
D=64
DYNAMIC=64
EOS=4
MAX_VOCAB=2048
MAX_BYTES=2_000_000*4
MAX_JSONL=128*1024*1024
MARKERS=["<pad>","<user>","<assistant>","<unk>","<end>"]
RELEASE_SHA='a1ce56eb39cb7129f0f8120614536ac2a876398a768ce2d29fd5a984b67cc118'
SPLIT=re.compile(r"\w+|[^\w\s]")

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D); self.qkv=nn.Linear(D,3*D); self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,3*D),nn.GELU(),nn.Linear(3*D,D))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,t,3,4,d//4).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(y.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)

class Model(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.emb=nn.Embedding(width,D)
        self.pos=nn.Parameter(torch.zeros(1,CONTEXT,D))
        self.blocks=nn.Sequential(Block(),Block(),Block(),nn.LayerNorm(D))
        self.head=nn.Linear(D,width)
    def forward(self,ids,targets=None):
        h=self.blocks(self.emb(ids)+self.pos[:,:ids.shape[1]])
        if targets is None:
            return self.head(h[:,-1])
        valid=targets!=-100
        return F.cross_entropy(self.head(h[valid]),targets[valid])

def json_read(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(raw): return hashlib.sha256(raw).hexdigest()

def bounded_read(path: Path, limit: int) -> bytes:
    with path.open("rb") as f:
        data = f.read(limit+1)
    if len(data)>limit:
        raise ValueError(f"{path.name}: local input exceeds allowed size")
    return data


def load_model(directory: Path, *, release=False):
    """Read only flat little-endian f32; never unpickle or fetch a model."""
    directory = Path(directory)
    if (directory/"model").is_dir():
        directory = directory/"model"
    m = json.loads(bounded_read(directory/"meta.json", 256*1024))
    if not isinstance(m,dict) or m.get("schema")!=1:
        raise ValueError("Unsupported local Nérial manifest")
    vocab = m.get("vocab")
    if (not isinstance(vocab,list) or not 5<len(vocab)<=MAX_VOCAB
        or not all(isinstance(s,str) and 0<len(s)<=4096 for s in vocab)
        or len(set(vocab))!=len(vocab) or vocab[:5]!=MARKERS):
        raise ValueError("Invalid vocabulary")
    b = bounded_read(directory/"weights.bin",MAX_BYTES)
    b_sha = sha(b)
    if b_sha!=m.get("weights_sha256") or (release and b_sha!=RELEASE_SHA):
        raise ValueError("Weights do not match the trusted local manifest or Dialogue B baseline")
    model = Model(len(vocab)+DYNAMIC)
    ref = model.state_dict()
    desc = m.get("tensors")
    if not isinstance(desc,list) or len(desc)!=len(ref) or len(b)%4:
        raise ValueError("Invalid tensor count or byte alignment")
    raw = np.frombuffer(b,dtype="<f4")
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite model weights")
    n=0
    state={}
    for t in desc:
        if not isinstance(t,dict) or not isinstance(t.get("name"),str):
            raise ValueError("Invalid tensor descriptor")
        name, start, count, shape = (t.get(k) for k in ("name","offset","count","shape"))
        if (name not in ref or name in state or type(start) is not int or type(count) is not int
            or start!=n or count<1 or n+count>raw.size or shape!=list(ref[name].shape)
            or count!=ref[name].numel()):
            raise ValueError("Tensor offsets or shapes do not match this architecture")
        n+=count
        state[name]=torch.from_numpy(raw[start:n].astype(np.float32,copy=True)).view(shape)
    if n!=raw.size or n!=m.get("params"):
        raise ValueError("Incomplete or extra weights")
    model.load_state_dict(state,strict=True)
    return model,{s:i for i,s in enumerate(vocab)},m

def split(s): return SPLIT.findall(s)

def prompt(history,vocab):
    unknown={}; ids=[]
    for i,turn in enumerate(history):
        ids.append(1+i%2)
        for t in split(turn):
            idx=vocab.get(t)
            if idx is None:
                if t not in unknown and len(unknown)<DYNAMIC: unknown[t]=len(vocab)+len(unknown)
                idx=unknown.get(t,3)
            ids.append(idx)
    return ids+[2],unknown

def row(history,answer,vocab):
    x,u=prompt(history,vocab)
    y=[vocab.get(w,u.get(w,3)) for w in split(answer)]+[EOS]
    if 3 in y or len(x)+len(y)-1>CONTEXT: return None
    return x+y[:-1],[-100]*(len(x)-1)+y

@torch.inference_mode()
def generate(model,vocab,history,budget=56):
    model.eval()
    ids,unknown=prompt(history,vocab)
    table={i:s for s,i in (vocab|unknown).items()}
    output=[]
    for i in range(budget):
        s=model(torch.tensor([ids[-CONTEXT:]],dtype=torch.long))[0]
        s[:4]=-torch.inf; s[len(table):]=-torch.inf
        index=s.argmax().item()
        output.append(index)
        if index==EOS: break
        ids.append(index)
    text=re.sub(r" +([.,])",r"\1"," ".join(table[i] for i in output if i!=EOS))
    return re.sub(r" *(['-]) *",r"\1",text),output

def collect(paths):
    """Load explicitly named JSONL datasets. No directory discovery or downloads."""
    rows=[]
    for p in paths:
        p=Path(p)
        for i,line in enumerate(bounded_read(p,MAX_JSONL).decode("utf-8-sig").splitlines(),1):
            if not line.strip():
                continue
            try:
                r=json.loads(line)
                if not isinstance(r,dict):
                    raise ValueError("record must be an object")
                if "history" in r:
                    history,answer=r["history"],r["answer"]
                else:
                    messages=r["messages"]
                    if not isinstance(messages,list) or not messages or len(messages)%2:
                        raise ValueError("record must end in an assistant answer")
                    for j,t in enumerate(messages):
                        if t["role"]!=("user" if j%2==0 else "assistant"):
                            raise ValueError("roles must alternate")
                    history=[x["content"] for x in messages[:-1]]
                    answer=messages[-1]["content"]
                if (not isinstance(history,list) or not 1<=len(history)<=63 or len(history)%2!=1
                    or not all(isinstance(x,str) and x.strip() and len(x)<=4096 for x in (*history,answer))):
                    raise ValueError("invalid or oversized dialogue")
                task,example_id=r.get("task",""),r.get("id",str(i))
                if not isinstance(task,str) or not isinstance(example_id,str):
                    raise ValueError("task and id must be strings")
                rows.append((history,answer,task,example_id))
            except (KeyError, TypeError, ValueError) as err:
                raise ValueError(f"{p.name}:{i}: invalid JSONL example ({err})") from None
    return rows

def dedup(rows):
    by={}
    for h,a,task,id in rows:
        k="\x1f".join(re.sub(r"\s+",' ',s.strip()).lower() for s in h)
        if k not in by: by[k]=(h,a,task,id)
    return list(by.values())

def history_key(history):
    return tuple(re.sub(r"[^\w]+"," ",unicodedata.normalize("NFC",s).casefold()).strip() for s in history)

def require_disjoint(training,development):
    """Catch normalized exact prompt overlap; manual semantic split still required."""
    overlap={history_key(h) for h,*_ in training}&{history_key(h) for h,*_ in development}
    if overlap:
        raise ValueError(f"{len(overlap)} development prompt(s) duplicate training prompts")

def extend(model,vocab,rows,n,seed,with_input=0,copy_safe=False):
    if not n and not with_input: return model,vocab
    def is_copy(task):
        return task.startswith(('mémoire','confirmation','memory','position','inversion','reverse','copy','copie','repeat','rewrite'))
    lazy=set(); formal=set()
    if copy_safe:
        for h,a,task,_ in rows:
            hs=set(split(' '.join(h))); candidates=set(split(a))-set(vocab)
            if is_copy(task) or (len(candidates)==1 and set(split(a)).issubset(hs)):
                lazy.update(candidates & hs)
            else:
                formal.update(candidates)
    latent=lazy-formal
    counts=Counter(w for h,a,_,_ in rows for w in split(a) if w not in vocab and w not in latent)
    additions=[w for w,_ in sorted(counts.items(), key=lambda a:(-a[1],a[0]))[:n]]
    inputs=Counter(w for h,_,_,_ in rows for t in h for w in split(t) if w not in vocab and w not in latent)
    used=set(additions)
    additions.extend(w for w,_ in [pair for pair in sorted(inputs.items(),key=lambda z:(-z[1],z[0])) if pair[0] not in used][:with_input])
    # Expanded embeddings/decoder begin near comparable pretrained statistics;
    # every old static row stays exact. Keep dynamic-copy behavior by shifting old slots.
    if len(vocab)+len(additions)>MAX_VOCAB: raise ValueError("Vocabulary exceeds research loader limit")
    if not additions: return model,vocab
    torch.manual_seed(seed)
    old=len(vocab)
    out=Model(old+len(additions)+DYNAMIC)
    st=out.state_dict(); ref=model.state_dict()
    for key in st:
        if key not in ('emb.weight','head.weight','head.bias'):
            st[key].copy_(ref[key]);continue
        z=st[key];a=ref[key]
        z[:old].copy_(a[:old])
        z[old+len(additions):].copy_(a[old:])
        if additions:
            nrows=z[old:old+len(additions)]
            if key=='head.bias': nrows.fill_(a[:old].quantile(0.35).item()-0.7)
            else:
                srcidx=torch.randint(5,old,(len(additions),))
                nrows.copy_(.5*a[srcidx]+torch.randn_like(nrows)*a[:old].std()*.12)
    out.load_state_dict(st)
    return out, vocab|{s:old+i for i,s in enumerate(additions)}

def batch(rows,batch_size,gen,vocab_n,shuffle_dynamic):
    xs=[];ys=[]
    assert len(rows)==batch_size
    for x,y in rows:
        if shuffle_dynamic and gen.random()<0.45:
            k=16 if max(x+[0])<vocab_n+16 else DYNAMIC
            perm=list(range(k)); gen.shuffle(perm)
            def permute(s): return [v if v<vocab_n or v>=vocab_n+k else vocab_n+perm[v-vocab_n] for v in s]
            x,y=permute(x),permute(y)
        xs.append(x);ys.append(y)
    return collate(xs,ys)

def collate(xs,ys):
    t=max(map(len,xs))
    return torch.tensor([x+[0]*(t-len(x)) for x in xs]),torch.tensor([y+[-100]*(t-len(y)) for y in ys])

@torch.inference_mode()
def mean_loss(model,rows):
    model.eval()
    out=[]
    for i in range(0,len(rows),16):
        chunk=rows[i:i+16]
        xy=collate([x for x,y in chunk],[y for x,y in chunk]);out.append((model(*xy).item(),int((xy[1]!=-100).sum())))
    return sum(l*n for l,n in out)/sum(n for l,n in out) if out else None

def save(directory,model,vocab,base,training):
    directory.mkdir(exist_ok=False,parents=True)
    arrays=[]; tensors=[]; offset=0
    for name,value in model.state_dict().items():
        a=value.detach().cpu().contiguous().numpy().astype('<f4',copy=False); n=a.size
        assert np.isfinite(a).all()
        tensors.append(dict(name=name,offset=offset,count=n,len=n,shape=list(a.shape)))
        arrays.append(a.tobytes());offset+=n
    binary=b''.join(arrays)
    m={k:base[k] for k in ("schema","source_sha256","architecture") if k in base}
    m.update(variant="Dialogue B+ (continued training, experimental)",name="Nérial Dialogue B+",
             params=offset,vocab=list(vocab),tensors=tensors,weights_sha256=sha(binary),
             base_weights_sha256=base["weights_sha256"],training=training)
    m["architecture"]=dict(m.get("architecture",{}))
    for k in ("vocab","vocab_size","vocab_base","token_vocab","base_vocab"):
        if k in m["architecture"]: m["architecture"][k]=len(vocab)
    for k in ("n_vocab","output_vocab","vocab_total","output_width","vocab_with_dynamic"):
        if k in m["architecture"]: m["architecture"][k]=len(vocab)+DYNAMIC
    m["architecture"]["base_vocab"]=len(vocab)
    m["architecture"]["output_vocab"]=len(vocab)+DYNAMIC
    (directory/'meta.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (directory/'weights.bin').write_bytes(binary)
    return m['weights_sha256']

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',required=True,type=Path);p.add_argument('--resume',type=Path);p.add_argument('--specialize',nargs='*',default=[],type=Path);p.add_argument('--specialize-pct',type=int,default=0)
    p.add_argument('--new',nargs='+',required=True,type=Path)
    p.add_argument('--replay',nargs='*',default=[],type=Path)
    p.add_argument('--dev',nargs='*',default=[],type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--steps',type=int,default=600);p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--batch',type=int,default=24);p.add_argument('--lr',type=float,default=.0006)
    p.add_argument('--extend-vocab',type=int,default=0);p.add_argument('--extend-input',type=int,default=0);p.add_argument('--augment',action='store_true');p.add_argument('--threads',type=int,default=2)
    p.add_argument('--replay-pct',type=int,default=40);p.add_argument('--seed',type=int,default=211)
    p.add_argument('--no-shuffle-dynamic',action='store_true');p.add_argument('--copy-safe',action='store_true');p.add_argument('--task-balance',type=float,default=0)
    a=p.parse_args(argv)
    if not (a.steps>0 and 0<a.batch<=1024 and 0<=a.extend_vocab<=1024 and 0<=a.extend_input<=1024
            and 0<a.threads<=64 and 0<=a.replay_pct<100 and 0<=a.specialize_pct<100
            and 0<=a.task_balance<=1 and math.isfinite(a.lr) and a.lr>0 and a.save_every>=0):
        p.error("invalid training budget")
    if a.resume and (a.extend_vocab or a.extend_input):
        p.error("resuming preserves the vocabulary; do not request extension")
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    sources={f"{kind}:{i+1}":sha(bounded_read(path,MAX_JSONL)) for kind,paths in
        (("train",a.new),("replay",a.replay),("dev",a.dev),("specialize",a.specialize))
        for i,path in enumerate(paths)}
    basemodel,vocab,base=load_model(a.base,release=True)
    new=dedup(collect(a.new)); replay=dedup(collect(a.replay)); dev=dedup(collect(a.dev)); special=dedup(collect(a.specialize))
    if not new: raise ValueError("No new examples")
    require_disjoint(new+replay+special,dev)
    base_rows=[row(h,y,vocab) for h,y,_,_ in dev]
    base_loss=mean_loss(basemodel,[r for r in base_rows if r])
    if a.resume:
        model,vocab,resume=load_model(a.resume)
        if resume.get("base_weights_sha256")!=base["weights_sha256"]: raise ValueError("Resume lineage mismatch")
    else:
        model,vocab=extend(basemodel,vocab,new+replay,a.extend_vocab,a.seed,a.extend_input,a.copy_safe)
        resume={}
    if a.augment:
        synth=[]
        tup=['Question rapide : ', 'En français, ', "S'il te plaît, ", 'J’ai besoin de ton aide : ', 'Si possible, ', 'Juste une question, ']
        end=[" Merci.", " Tu peux être bref ?", " Je débute.", " Je n’ai pas compris.", " En une phrase.", " Je suis curieux."]
        rr=random.Random(631)
        for h,y,c,id in new:
            if len(h)==1:
                synth.append(([rr.choice(tup)+h[0]],y,c,id+'-prefix'))
                synth.append(([h[0]+rr.choice(end)],y,c,id+'-suffix'))
        new=dedup(new+synth)
    require_disjoint(new+replay+special,dev)
    initial_state={k:v.clone() for k,v in model.state_dict().items()}
    def representable(examples):
        out=[row(h,y,vocab) for h,y,_,_ in examples]
        return [r for r in out if r is not None]
    new_rows=representable(new); replay_rows=representable(replay); dev_rows=representable(dev)
    if not new_rows: raise ValueError("None of the new examples can be represented")
    def group(x):
        if 'définition' in x or x=='focus-distracteur':return 'concept'
        if x.startswith(('mémoire','confirmation','memory','position','inversion','reverse','copy','copie','repeat','rewrite')): return 'copie'
        if x in ('greet','thanks','bye','mood','who','ask_context','learn','project','comfort','focus-dialogue'):return 'dialogue'
        if x in ('clarification','précision','scope','limitation','cannot','uncertain'):return 'précision'
        return 'autre'
    groups=[group(task) for h,y,task,_ in new if row(h,y,vocab) is not None]
    gc=Counter(groups)
    weights=[gc[g]**(-a.task_balance) for g in groups]
    n_replay=round(a.batch*a.replay_pct/100) if replay_rows else 0
    special_rows=representable(special)
    n_special=round(a.batch*a.specialize_pct/100) if special_rows else 0
    if a.batch<=n_replay+n_special: raise ValueError("Replay/specialization leaves no training examples per batch")
    print(json.dumps(dict(torch=torch.__version__,base_weights_sha256=base['weights_sha256'],fixed_vocab=len(vocab),
        new_input=len(new),new_kept=len(new_rows),replay_input=len(replay),replay_kept=len(replay_rows),
        dev_input=len(dev),dev_kept=len(dev_rows),base_dev_coverage=sum(r is not None for r in base_rows),
        base_dev_nll=base_loss,seed=a.seed,threads=a.threads,batch=a.batch,lr=a.lr,replay_per_batch=n_replay,specialize_example_count=len(special_rows),specialize_per_batch=n_special),
        ensure_ascii=False),flush=True)
    rng=random.Random(a.seed)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    start=time.monotonic();curve=[]
    milestones={1,a.steps,*(range(100,a.steps+1,100))}
    dev_start=mean_loss(model,dev_rows)
    if a.out.exists(): raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    for step in range(1,a.steps+1):
        model.train()
        # A separate quota keeps the small curated corpus from being drowned by replay.
        examples=rng.choices(new_rows,weights=weights,k=a.batch-n_replay-n_special)
        if n_special: examples+=rng.choices(special_rows,k=n_special)
        if n_replay: examples+=rng.choices(replay_rows,k=n_replay)
        X,Y=batch(examples,len(examples),rng,len(vocab),not a.no_shuffle_dynamic)
        opt.zero_grad(set_to_none=True)
        loss=model(X,Y);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True).item()
        # Cosine anneal toward 10% of the starting LR.
        opt.param_groups[0]['lr']=a.lr*(.1+.45*(1+math.cos(math.pi*(step-1)/a.steps)))
        opt.step()
        if step in milestones or (a.save_every and step%a.save_every==0):
            r=dict(step=step,train_nll=loss.item(),grad_norm=grad,dev_nll=mean_loss(model,dev_rows),
                   elapsed_s=time.monotonic()-start)
            print(json.dumps(r),flush=True);curve.append(r)
        if step==a.steps or (a.save_every and step%a.save_every==0):
            counts=sum(torch.count_nonzero(v!=initial_state[k]).item() for k,v in model.state_dict().items())
            count_total=sum(v.numel() for v in model.state_dict().values())
            training=dict(seed=a.seed,steps=step,lr=a.lr,replayed=n_replay,new_examples=len(new_rows),
                          replay_examples=len(replay_rows),specialize_examples=len(special_rows),specialize_per_batch=n_special,
                          resume_weights_sha256=resume.get("weights_sha256"),dev_examples=len(dev_rows),dev_start_nll=dev_start,
                          updated_weights=counts,params=count_total,elapsed_s=time.monotonic()-start,sources=sources)
            ckpt=a.out/('final' if step==a.steps else f'step-{step}')
            exported=save(ckpt,model,vocab,base,training)
            print(json.dumps(dict(checkpoint=ckpt.name,weights_sha256=exported,**training),ensure_ascii=False),flush=True)
    (a.out/'curve.json').write_text(json.dumps(curve,indent=2)+'\n',encoding='utf-8')

if __name__=="__main__":main()
