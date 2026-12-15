"""Local preview API with a user-confirmed, post-development default."""
from common import *
from flask import Flask,jsonify,request,send_from_directory
import threading
from datetime import datetime,timezone
from uuid import uuid4

def create_app(engine=None,audit_dir=OUT/'runtime_records'):
    app=Flask(__name__);app.config['MAX_CONTENT_LENGTH']=1024*1024
    state={'engine':engine};lock=threading.Lock()
    def process(text,policy,mode):
        result=runtime_unlocked().predict(text,policy,mode)
        if audit_dir is not None:
            directory=Path(audit_dir);directory.mkdir(parents=True,exist_ok=True)
            item={'record_id':uuid4().hex,'timestamp':datetime.now(timezone.utc).isoformat(),
                  'text_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest(),'text_length':len(text),**result}
            file='manual_queue.jsonl' if result['needs_human_review'] else 'completed_results.jsonl'
            with (directory/file).open('a',encoding='utf-8') as stream:stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
            result['record_id']=item['record_id']
        return result
    @app.get('/')
    def index():return send_from_directory(OUT/'frontend','index.html')
    @app.get('/api/health')
    def health():
        available=all(p.exists() for p in [ROOT/'models/v3/model_bundle.pt',OUT/'deployment/policies.json',OUT/'deployment/selection.json'])
        default=read(OUT/'deployment/policies.json').get('default_policy') if available else None
        return jsonify({'status':'ok' if available else 'model_not_ready','version':'mvp_v4','roberta_available':available,'default_policy':default}),200 if available else 503
    @app.get('/api/model_info')
    def info():
        if not (OUT/'deployment/selection.json').exists():return jsonify({'error':'演示策略尚未准备完成'}),503
        policies=read(OUT/'deployment/policies.json')
        selection=read(OUT/'deployment/selection.json')
        resultpath=OUT/'acceptance'/f"{selection['evaluation_name']}_metrics.json"
        return jsonify({'version':'mvp_v4','architecture':'双头精判 · 意图三档 · 可选低成本初筛',
          'policies':policies['policies'],'default_policy':policies.get('default_policy'),'default_mode':policies.get('default_mode','full'),'results':read(resultpath) if resultpath.exists() else [],
          'note':'保留v3双头权重、采用v4决策策略；同一批数据复用的开发评估；演示模型与外层评估模型分开；默认0.5%/0.5%在开发评估后选定，非线上误差保证；来源仅作账号汇总辅助，未知量不能算真人'})
    @app.get('/api/examples')
    def examples():return jsonify({})
    @app.post('/api/detect')
    def detect():
        body=request.get_json(silent=True)
        if not isinstance(body,dict):return jsonify({'error':'需要JSON对象'}),400
        if not isinstance(body.get('text'),str) or not body['text'].strip() or len(body['text'])>20000:return jsonify({'error':'需要1至20000字符的text'}),400
        if not isinstance(body.get('policy_id'),str) or not body['policy_id']:return jsonify({'error':'请先选择演示策略'}),400
        if body.get('mode','full') not in ['full','cascade']:return jsonify({'error':'无效模式'}),400
        try:
            with lock:return jsonify(process(body['text'],body['policy_id'],body.get('mode','full')))
        except ValueError as e:return jsonify({'error':str(e)}),400
        except RuntimeError as e:return jsonify({'error':str(e)}),503
    def runtime_unlocked():
        # Called with lock held; do not acquire it a second time.
        if state['engine'] is None:
            from runtime import Runtime
            state['engine']=Runtime()
        return state['engine']
    @app.post('/api/batch')
    def batch():
        body=request.get_json(silent=True)
        if not isinstance(body,dict):return jsonify({'error':'需要JSON对象'}),400
        texts=body.get('texts');policy=body.get('policy_id');mode=body.get('mode','full')
        if not isinstance(texts,list) or not 1<=len(texts)<=200 or any(not isinstance(t,str) or not t.strip() or len(t)>20000 for t in texts):return jsonify({'error':'texts需要1至200条非空评论，每条最多20000字符'}),400
        if not isinstance(policy,str) or not policy or mode not in ['full','cascade']:return jsonify({'error':'需要有效策略和模式'}),400
        try:
            with lock:results=[process(t,policy,mode) for t in texts]
            return jsonify({'results':results})
        except ValueError as e:return jsonify({'error':str(e)}),400
        except RuntimeError as e:return jsonify({'error':str(e)}),503
    return app

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=5001);a=p.parse_args()
    print(f'Local preview: http://127.0.0.1:{a.port}; no browser opened',flush=True)
    create_app().run(host='127.0.0.1',port=a.port,debug=False)
