"""Local v3 training derivatives: intent selection for both arms, one paired seed. Original modules untouched."""
from common import *
from experiment_v2 import *
import experiment_v2 as v2
import math,time

def torch_fit(train,val,test,mode,seed,base,tokenizer_path,lrs,epochs,save_dir=None,intent_only=False):
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from model_def import DualHeadRobertaClassifier
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    train=training_subset(train,mode,seed).reset_index(drop=True)
    val=val.reset_index(drop=True);test=test.reset_index(drop=True)
    single=False
    assert mode=='weighted'
    def encode(df):
        if not len(df):return {'input_ids':torch.empty((0,256),dtype=torch.long),'attention_mask':torch.empty((0,256),dtype=torch.long)}
        return tokenizer(df.text.tolist(),truncation=True,max_length=256,padding='max_length',return_tensors='pt')
    encodings=[encode(frame) for frame in [train,val,test]]
    labels=[torch.tensor(np.stack([(frame.source=='human').astype(int),(frame.intent=='poisoned').astype(int)],1),dtype=torch.long) for frame in [train,val,test]]
    def batches(enc,ys,shuffle=False):
        order=torch.randperm(len(ys)) if shuffle else torch.arange(len(ys))
        for ids in order.split(16):
            if not len(ids):continue
            # Trim padded tail, retaining token alignment.
            length=int(enc['attention_mask'][ids].sum(1).max())
            yield {k:v[ids,:length].to(device) for k,v in enc.items()},ys[ids].to(device)
    def evaluate(model,which):
        model.eval();values=[];loss_sum=0
        with torch.inference_mode():
            for enc,ys in batches(encodings[which],labels[which]):
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    s,i=model(**enc)
                    loss=torch.nn.functional.cross_entropy(i,ys[:,1])
                loss_sum+=float(loss)*len(ys)
                values.append(torch.stack([s[:,0]-s[:,1],i[:,1]-i[:,0]],1).float().cpu().numpy())
        return np.concatenate(values) if values else np.empty((0,2)),loss_sum/max(len(labels[which]),1)
    best_overall=float('inf');best_state=None;best_lr=None;histories=[];best_epoch=0
    for lr in lrs:
        seed_all(seed)
        model=DualHeadRobertaClassifier(base).to(device)
        if intent_only:
            for param in model.source_head.parameters():param.requires_grad=False
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.01)
        steps=int(np.ceil(len(train)/16))*epochs
        scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(.1*steps),num_training_steps=steps)
        weights=[]
        for col in [0,1]:
            counts=torch.bincount(labels[0][:,col],minlength=2).float()
            weights.append((len(train)/(2*counts.clamp_min(1))).to(device) if mode=='weighted' else None)
        local_best=float('inf');patience=0
        for epoch in range(epochs):
            model.train();total=0.;n=0;start=time.time()
            for enc,ys in batches(encodings[0],labels[0],True):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    s,i=model(**enc)
                    loss=torch.nn.functional.cross_entropy(s,ys[:,0],weight=weights[0])
                    iloss=torch.nn.functional.cross_entropy(i,ys[:,1],weight=weights[1])
                    loss=iloss if intent_only else .5*loss+.5*iloss
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();scheduler.step()
                total+=float(loss.detach())*len(ys);n+=len(ys)
            vm,vl=evaluate(model,1)
            histories.append({'lr':lr,'epoch':epoch+1,'train_loss':total/n,'val_loss':vl,'seconds':time.time()-start})
            print(f'{mode} lr={lr} epoch={epoch+1} val={vl:.4f} seconds={time.time()-start:.1f}',flush=True)
            if vl<local_best-1e-5:local_best=vl;patience=0
            else:patience+=1
            if vl<best_overall:
                best_overall=vl;best_lr=lr;best_epoch=epoch+1
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if patience>=2:break
        del model,optimizer,scheduler
        if device=='cuda':torch.cuda.empty_cache()
    model=DualHeadRobertaClassifier(base).to(device);model.load_state_dict(best_state)
    vm,_=evaluate(model,1);tm,_=evaluate(model,2)
    if save_dir:
        save_dir.mkdir(parents=True,exist_ok=True)
        torch.save({'model_state_dict':best_state,'config':{'model_name':base,'dropout':.3,'max_length':256},
                    'source_temperature':1.,'intent_temperature':1.},save_dir/'model_bundle.pt')
        tokenizer.save_pretrained(save_dir);model.encoder.config.save_pretrained(save_dir)
    meta={'n_train':len(train),'learning_rate':best_lr,'best_epoch':best_epoch,'best_validation_loss':best_overall,'history':histories,
          'device':device,'seed':seed,'fresh_pretrained_base':base,'source_control':False,'intent_only':intent_only,'selection_metric':'unweighted intent validation cross entropy'}
    del model,best_state
    if device=='cuda':torch.cuda.empty_cache()
    return vm,tm,meta

def fixed_fit(train,test,mode,seed,base,lr,epochs,save_dir=None,intent_only=False):
    """Fresh final refit; budget chosen only from inner early-stop fits, no test selection."""
    import torch
    from transformers import AutoTokenizer,get_linear_schedule_with_warmup
    from model_def import DualHeadRobertaClassifier
    v2.seed_all(seed);torch.set_num_threads(4)
    train=v2.training_subset(train,mode,seed).reset_index(drop=True);single=mode=='source_control'
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/roberta_dual_head'),local_files_only=True)
    enc=[tok(f.text.tolist(),max_length=256,truncation=True,padding='max_length',return_tensors='pt') for f in [train,test]]
    ys=torch.tensor(np.stack([(train.source=='human').astype(int),(train.intent=='poisoned').astype(int)],1),dtype=torch.long)
    def batches(which,shuffle=False):
        order=torch.randperm(len(enc[which]['input_ids'])) if shuffle else torch.arange(len(enc[which]['input_ids']))
        for ids in order.split(16):
            length=int(enc[which]['attention_mask'][ids].sum(1).max())
            yield ids,{k:v[ids,:length].to(device) for k,v in enc[which].items()}
    model=DualHeadRobertaClassifier(base).to(device)
    if intent_only:
        for p in model.source_head.parameters():p.requires_grad=False
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.01)
    # Keep the 12-epoch schedule horizon used in inner fits even when refit stops earlier.
    steps=math.ceil(len(train)/16)*12
    sched=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    weights=[(len(train)/(2*torch.bincount(ys[:,k],minlength=2).float().clamp_min(1))).to(device) if mode=='weighted' else None for k in [0,1]]
    history=[];started=time.perf_counter()
    for epoch in range(epochs):
        model.train();total=0;begin=time.perf_counter()
        for ids,b in batches(0,True):
            y=ys[ids].to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                s,i=model(**b);loss=torch.nn.functional.cross_entropy(s,y[:,0],weight=weights[0])
                iloss=torch.nn.functional.cross_entropy(i,y[:,1],weight=weights[1])
                loss=iloss if intent_only else .5*loss+.5*iloss
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sched.step();total+=float(loss.detach())*len(ids)
        history.append({'epoch':epoch+1,'train_loss':total/len(train),'seconds':time.perf_counter()-begin})
        print('refit',mode,epoch+1,'loss',round(total/len(train),4),flush=True)
    model.eval();margins=[]
    with torch.inference_mode():
        for _,b in batches(1):
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):s,i=model(**b)
            margins.append(torch.stack([s[:,0]-s[:,1],i[:,1]-i[:,0]],1).float().cpu().numpy())
    if save_dir:
        save_dir.mkdir(parents=True,exist_ok=True)
        torch.save({'model_state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'config':{'model_name':base,'dropout':.3,'max_length':256},'source_temperature':1.,'intent_temperature':1.},save_dir/'model_bundle.pt')
        tok.save_pretrained(save_dir);model.encoder.config.save_pretrained(save_dir)
    meta={'n_train':len(train),'learning_rate':lr,'epochs':epochs,'history':history,'device':device,'seed':seed,'wall_seconds':time.perf_counter()-started,'fresh_base':base}
    del model,opt,sched
    if device=='cuda':torch.cuda.empty_cache()
    return np.concatenate(margins),meta
