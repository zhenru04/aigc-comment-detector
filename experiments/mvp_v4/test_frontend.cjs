const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(path.join(__dirname,'frontend','index.html'),'utf8');
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1].replace(/\n\s*init\(\);/,'');
const nodes=new Map();
function node(id){if(!nodes.has(id))nodes.set(id,{value:'',checked:false,textContent:'',innerHTML:'',style:{},children:[],attrs:{},
  classList:{add(){},remove(){}},setAttribute(k,v){this.attrs[k]=v;},appendChild(x){this.children.push(x);},addEventListener(){},focus(){}});return nodes.get(id);}
const sandbox={document:{getElementById:node,querySelectorAll(){return [];},querySelector:node,createElement(){return node('tmp'+Math.random());}},
  location:{search:'',protocol:'http:'},URLSearchParams,console};
vm.createContext(sandbox);vm.runInContext(code,sandbox);
const result={abstain:false,quadrant:null,reason:'快速通过',source:{label:'not_assessed',probability_ai:null},
 intent:{label:'clean',probability_poisoned:.01},decision:'auto_pass',stage:'tfidf',rule_risk_score:0,evidence_tags:{text_observable:[]}};
sandbox.result=result;vm.runInContext('processResult(result)',sandbox);
assert.equal(node('gauge-source-val').textContent,'—');assert.equal(node('roberta-source-pred').textContent,'来源未评估');
assert.equal(node('res-decision').textContent,'自动通过');
result.source={label:'undetermined',probability_ai:.5};result.stage='roberta';
vm.runInContext('processResult(result)',sandbox);assert.equal(node('roberta-source-pred').textContent,'来源未定');assert.equal(node('res-decision').textContent,'自动通过');
node('budget-select').value='a0.005_b0.01';node('rules-select').checked=true;
assert.equal(vm.runInContext('selectedPolicy()',sandbox),'a0.005_b0.01_r1');
const policies=JSON.parse(fs.readFileSync(path.join(__dirname,'deployment','policies.json'),'utf8'));
sandbox.mockInfo={policies:policies.policies,default_policy:policies.default_policy,default_mode:policies.default_mode,
 results:JSON.parse(fs.readFileSync(path.join(__dirname,'acceptance','v3_dual_metrics.json'),'utf8'))};
sandbox.fetch=async()=>({ok:true,json:async()=>sandbox.mockInfo});
vm.runInContext('fetchModelInfo()',sandbox).then(()=>{
 assert.equal(node('budget-select').value,'a0.005_b0.005');
 assert.equal(node('rules-select').checked,false);assert.equal(node('mode-select').value,'full');
 assert.equal(vm.runInContext('selectedPolicy()',sandbox),'a0.005_b0.005_r0');
 const footer=vm.runInContext('DOM.modelMetrics.textContent',sandbox);
 assert(footer.includes('正常误标 4/992'));assert(footer.includes('真人正常误标 4/139'));
 assert(footer.includes('真人正常必审 30/139'));
 console.log(JSON.stringify({status:'passed',checks:['javascript_syntax','no_fabricated_source_for_fast_pass','unknown_source_not_manual','explicit_budget_and_rules','confirmed_default_applied','human_subgroup_footer'],visual_browser_review:'not performed; original layout retained'}));
}).catch(e=>{console.error(e);process.exitCode=1;});
