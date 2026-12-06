import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import warnings
warnings.filterwarnings("ignore")
from settings import app
from flask import jsonify, request
from model.forms import *
import requests as rs, re
from datetime import datetime
from apscheduler.schedulers.background import BackgroundScheduler
import multiprocessing
import service.reader as reader
import service.auto_chunking as ac
from waitress import serve
num_cores = max(multiprocessing.cpu_count() - 2, 2)
if num_cores > 4:
    num_cores = 4


@app.route('/api/chat/', methods=['GET', 'POST'])
def chat():
    cal = ac.Token_calculator()
    ch = ac.Chat_openai()
    chg = ac.Chat_gemini()
    chm = ac.Chat_mistral()
    chb = ac.Chat_bahasa()
    dt_js = request.json
    ques = dt_js["question"]
    texts = dt_js["texts"]
    top_p = dt_js["top_p"]
    promp_u = dt_js["prompt"]
    model = dt_js["model"]
    temp = dt_js["temperature"]
    last_a = dt_js["last_answer"]
    us_id = dt_js["user_id"]
    tsk_id = dt_js["task_id"]
    ap_key = dt_js["api_key"]
    ser = dt_js["server"]

    try:
        history = dt_js["history_chat"]
        if history is None:
            history = []
    except Exception as e:
        history = []

    prompt = ch.promt
    prompt = prompt + ' ' + ques
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Start Processing Chat at:', dt_string)
    try:
        if "gemini" in model:
            ans = chg.chat(ques, texts, promp_u, top_p, temp, model, last_a, us_id, tsk_id, ap_key, history, ser)
        elif "mistral" in model:
            ans = chm.chat(ques, texts, promp_u, top_p, temp, model, last_a, us_id, tsk_id, ap_key, history, ser)
        elif "bahasa" in model  or "DeepSeek" in model or "llama" in model or "qwen2" in model:
            ans = chb.chat(ques, texts, promp_u, top_p, temp, model, last_a, us_id, tsk_id, ap_key, history, ser)
        else:
            ans = ch.chat(ques, texts, promp_u, top_p, temp, model, last_a, us_id, tsk_id, ap_key, history, ser)
        if type(ans) == str:
            return jsonify({"status": 400, "message": ans})
        q_e_p = cal.calc([ques]) * 0.0001 * 15000 / 1000
        q_p = cal.calc([prompt]) * 0.0015 * 15000 / 1000
        a_p = cal.calc([ans[0]]) * 0.002 * 15000 / 1000 + cal.calc([ans[1]]) * 0.002 * 15000 / 1000
        cal.total = q_e_p
        cal.total = cal.total + (q_p + a_p)
    except Exception as e:
        print(e)
        return jsonify({"status": 400, "message": e})
    hrg = '\n Harga embedding pertanyaan: Rp. ' + str(q_e_p)
    hrg += ('\n' + 'Harga input completion: Rp. ' + str(q_p))
    hrg += ('\n' + 'Harga output completion: Rp. ' + str(a_p))
    hrg += ('\n' + 'Harga total: Rp. ' + str(int(cal.total)))
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Finished Processing Chat at:', dt_string)
    return jsonify({'status': 200, 'answer': ans[0], 'topic_name': ans[1], 'price': hrg})

@app.route('/api/quest/', methods=['GET', 'POST'])
def quest():
    ques = request.form.get("question")
    cal = ac.Token_calculator()
    us_id = request.form.get("user_id")
    tsk_id = request.form.get("task_id")
    ap_key = request.form.get("api_key")
    last_a = request.form.get("last_answer")
    ser = request.form.get("server")
    emb_mod = request.form.get("embedding_model")
    if not request.form.get("embedding_dimensions"):
        emb_dim = None
    else:
        emb_dim = int(request.form.get("embedding_dimensions"))
        
    # Hardcoded for lintasarta
    emb_mod = 'bge-multilingual-gemma2'
    emb_dim = 3584

    emb = ac.Embed_Man_OpenAI(emb_mod, emb_dim)
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Start Processing Question Embedding at:', dt_string)
    try:
        em_res = emb.embed_manual_openai(ques, us_id, tsk_id, ap_key, last_answer=last_a, ser=ser)
        if type(em_res) == str:
            return jsonify({"status": 400, "message": em_res})
        cal.total = cal.calc([ques])
        dt ={}
        dt['status'] = 200
        dt['vector'] = em_res
        dt['price'] = str(int(cal.total))
    except Exception as e:
        print(e)
        return jsonify({"status": 400, "message": e})
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Finished Processing Question Embedding at:', dt_string)
    return jsonify(dt)

@app.route('/api/embed/', methods=['GET', 'POST'])
def embed():
    texts = request.form.get("text")
    cal = ac.Token_calculator()
    us_id = request.form.get("user_id")
    tsk_id = request.form.get("task_id")
    ap_key = request.form.get("api_key")
    ser = request.form.get("server")
    emb_mod = request.form.get("embedding_model")
    if not request.form.get("embedding_dimensions"):
        emb_dim = None
    else:
        emb_dim = int(request.form.get("embedding_dimensions"))
    
    # Hardcoded for lintasarta
    emb_mod = 'bge-multilingual-gemma2'
    emb_dim = 3584

    emb = ac.Embed_Man_OpenAI(emb_mod, emb_dim)
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Start Processing Document Embedding at:', dt_string)
    try:
        em_res = emb.embed_manual_openai(texts, us_id, tsk_id, ap_key, ser=ser)
        if type(em_res) == str:
            return jsonify({"status": 400, "message": em_res})
        cal.total = cal.calc(texts)
        dt ={}
        dt['status'] = 200
        dt['vector'] = em_res
        dt['price'] = str(int(cal.total))
    except Exception as e:
        print(e)
        return jsonify({"status": 400, "message": e})
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Finished Processing Document Embedding at:', dt_string)
    return jsonify(dt)

@app.route('/api/all_embed/', methods=['GET', 'POST'])
def all_embed():
    dt_js = request.json
    texts = dt_js["texts"]
    us_id = dt_js["user_id"]
    tsk_id = dt_js["task_id"]
    ap_key = dt_js["api_key"]
    ser = dt_js["server"]
    cre = ac.Credits_(ser)
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Start Processing check all balance Embedding at:', dt_string)
    try:
        texts = ' '.join(texts)
        mod = "text-embedding-ada-002"
        suff = cre.check(texts, mod, ap_key)
        if not suff:
            return jsonify({"status": 400, "message": "not sufficient or error in check credits of all embeddings process {} , user_id : {},  task_id : {} process".format(
                "completion",
                us_id, tsk_id)})
        dt ={}
        dt['status'] = 200
        dt['allow'] = True
    except Exception as e:
        print(e)
        return jsonify({"status": 400, "message": e})
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print('Finished Processing check all balance Embedding at:', dt_string)
    return jsonify(dt)

def f_emb():
    scheduler.pause()
    # params_ = {"type": "embed",
    #            "api_token": "rmB58DfwNfgF5RXT0f7yD1oftOdW272MXAqOe5PXRau8dIBBGiLSo5VWompvHR9qS7cULrvltwSacjnF"
    #            }
    params_ = {"type": "embed"
               }
    staging_token = "LrGKetZbG09Z5JdmEIy45CkupIxHIbUg4UgLHmtWGC3pZrNMg9j9qhsoFhqkL0GtzK6xdNRJSQ1RWCeo"
    headers = {'Authorization' : 'Bearer ' + staging_token}
    links = ["https://dashboard.re-i.ai/api/event"]
    links_post = ["https://dashboard.re-i.ai/api/event"]
    cvt = rs.get(links[0], params=params_, headers=headers)
    if cvt.text:
        if not re.findall("<!doctype html|html", cvt.text.lower()):
            cvt = cvt.text.replace('\\', '')
            cvt = eval(cvt)
            queue = cvt['id']
            url = cvt['data']['file_url']
            # url = request.form.get('url')
            # queue = request.form.get('id')
            cal = ac.Token_calculator()
            em = ac.Embed_Man_OpenAI()
            overlay = ac.Overlay()
            r = reader.Reader()
            text = r.reader(url)
            chunks = overlay.overlay(text)
            ems = [em.embed_manual_openai(jj) for jj in chunks]
            cal.total = cal.calc(chunks)
            cal.total = cal.total * 0.0001 * 15000 / 1000
            cal.total = int(cal.total)
            harga = "\n Harga Embedding : Rp. " + str(cal.total)
            dt= {}
            dt['data']={}
            dtt = dt['data']
            dt['event_id'] = queue
            dtt['chunk'] = chunks
            dtt['vector'] = ems
            dtt['price'] = harga
            rs.post(links_post, jsonify(dt), headers=headers)
    scheduler.resume()


if __name__ == "__main__":
    # scheduler = BackgroundScheduler()
    # scheduler.add_job(func=f_emb, trigger="interval", seconds=5, max_instances=1)
    # scheduler.start()
    # app.run(host="127.0.0.1", port=5000, debug=True, threaded=True, use_reloader=True)
    # app.run(host="0.0.0.0", port=5000,  threaded=True)
    serve(app, host="0.0.0.0", port=5001)