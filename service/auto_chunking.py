import re, openai, os
from tenacity import retry, wait_random_exponential, stop_after_attempt
import requests
import json
import google.generativeai as genai
from mistralai.client import MistralClient
from mistralai.models.chat_completion import ChatMessage
from settings import openai_api_key, mistral_api_key, genai_api_key, bahasa_api_key, bahasa_api_base_url, rei_credit_api

class Overlay:
    def overlay(self, var_txt, set_over=3, set_char = 1000):
        var_txt = re.sub("[\n\t]", " ", var_txt)
        var_txt = re.sub("[ ]+", " ", var_txt)
        var_txt = var_txt.split(' ')
        var_txt_p = len(var_txt)
        if var_txt_p < set_char:
            return [' '.join(var_txt)]
        else:
            var_txt_p_l = [len(g) for g in var_txt]
            var_txt_spl = []
            var_txt_temp = 0
            for ind, g in enumerate(var_txt_p_l):
                var_txt_temp += g
                if var_txt_temp > set_char:
                    var_txt_spl.append(ind)
                    var_txt_temp = 0
            var_pl = len(var_txt_spl)
            if var_pl == 1:
                return [' '.join(var_txt[:var_txt_spl[0]]), ' '.join(var_txt[var_txt_spl[0] - set_over:])]
            else:
                res = []
                for ind, g in enumerate(var_txt_spl):
                    if ind+1 == len(var_txt_spl):
                        res.append(' '.join(var_txt[var_txt_spl[ind - 1] - set_over: var_txt_spl[ind]]))
                        res.append(' '.join(var_txt[var_txt_spl[ind] - set_over:]))
                    elif ind == 0:
                        res.append(' '.join(var_txt[:var_txt_spl[0]]))
                    else:
                        res.append(' '.join(var_txt[var_txt_spl[ind - 1] - set_over: var_txt_spl[ind]]))
        return res

class Embed_Man_OpenAI():
    def __init__(self, model="bge-multilingual-gemma2", dim=768):
        # os.environ['OPENAI_API_KEY'] = openai_api_key
        # openai.api_base = "https://api.openai.com/v1"
        # openai.api_key = openai_api_key

        # Hardcoded for lintasarta
        os.environ['OPENAI_API_KEY'] = bahasa_api_key
        openai.api_key = bahasa_api_key
        openai.api_base = bahasa_api_base_url

        self.model = model
        self.dim = dim
        self.mod_dim = {'text-embedding-ada-002': [1536], 'text-embedding-3-small': [512, 1536],
         'text-embedding-3-large': [256, 1024, 3072], 'bge-multilingual-gemma2': [3584]}
        if self.model == None:
            self.model = list(self.mod_dim.keys())[0]
            self.dim = self.mod_dim[list(self.mod_dim.keys())[0]][0]

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def get_embedding(self, text: str, model, dim):
        # openai.api_base = "https://api.openai.com/v1"
        # openai.api_key = openai_api_key
        
        # Hardcoded for lintasarta
        openai.api_key = bahasa_api_key
        openai.api_base = bahasa_api_base_url
        if model == str(list(self.mod_dim.keys())[0]):
            return openai.Embedding.create(input=[text], model=model)
        else:
            # Hardcoded for lintasarta
            return openai.Embedding.create(input=[text], model=model)
            # return openai.Embedding.create(input=[text], model=model, dimensions=dim)

    def embed_manual_openai(self, text, us_id, tsk_id, ap_k, last_answer="", ser="test"):
        if last_answer != "":
            mem_res = self.memory(last_answer, text, us_id, tsk_id, ap_k, ser)
            if type(mem_res) == str:
                return mem_res
            else:
                text = mem_res[0]
        # model = "text-embedding-ada-002"
        model = self.model
        if not model in list(self.mod_dim.keys()):
            return "not found model embedding {} or error in check credits on embedding process {} , user_id : {},  task_id : {} process".format(
                model, "embedding",
                us_id, tsk_id)
        if not self.dim in self.mod_dim[model]:
            return "not found dimensions on model embedding {} or error in check credits on embedding process {} , user_id : {},  task_id : {} process".format(
                str(self.dim), "embedding",
                us_id, tsk_id)
        cre = Credits_(ser)
        suff = cre.check(text, model, ap_k)
        if not suff:
            return "not sufficient or error in check credits on embedding process {} , user_id : {},  task_id : {} process".format(
                "embedding",
                us_id, tsk_id)
        embedding = self.get_embedding(text, model=model, dim=self.dim)
        cres = Credits_(ser)
        usages = embedding['usage']
        us = cres.usage(usages, model, "embedding", us_id, tsk_id, ap_k)
        if type(us) == str:
            return us
        embedding = embedding["data"][0]["embedding"]
        return embedding

    def memory(self, last_answer, quest, us_id, tsk_id, ap_k, ser="test"):
        template = """Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question in follow up question's languages. Chat History: {chat_history}. Follow Up Input: {question}. Standalone question:""".format(chat_history=last_answer, question=quest)
        # model = "gpt-3.5-turbo"
        os.environ['OPENAI_API_KEY'] = bahasa_api_key
        openai.api_key = bahasa_api_key
        openai.api_base = bahasa_api_base_url
        model = 'la-bahasa-11B'
        cre = Credits_(ser)
        suff = cre.check(quest, model, ap_k)
        if not suff:
            return "not sufficient in memory process after chat {} , user_id : {},  task_id : {} process".format(
                "completion",
                us_id, tsk_id)
        chat_completion = openai.ChatCompletion.create(model=model,
                                                       messages=[{"role": "user", "content": template}])
        usages = chat_completion['usage']
        us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
        if type(us) == str:
            return us
        return [chat_completion.choices[0].message.content]

import tiktoken
from typing import (Union, Set, Tuple, Literal)

class Token_calculator:
    def __init__(self):
        self.allowed_special: Union[Literal["all"], Set[str]] = set()
        self.disallowed_special: Union[Literal["all"], Set[str], Tuple[()]] = "all"
        self.model: str = "text-embedding-ada-002"
        self.total = 0
    def calc(self, texts):
        tokens = []
        for text in texts:
            encoding = tiktoken.model.encoding_for_model(self.model)
            token = encoding.encode(
                text,
                allowed_special=self.allowed_special,
                disallowed_special=self.disallowed_special,
            )
            tokens.append(token)
        return sum([len(g) for g in tokens])

class Chat_openai:
    def __init__(self):
        os.environ['OPENAI_API_KEY'] = openai_api_key
        index_name = "all-in-one"
        self.q_e = Embed_Man_OpenAI()
        openai.api_key = openai_api_key
        openai.api_base = "https://api.openai.com/v1"
        self.promt = """You will act as an expert in the capital market regulation in Indonesia. Your role is to analyze and provide accurate answers to questions based on the information provided in the 'context' below. To ensure up-to-date information, prioritize the most recent regulation available in your database when selecting the 'context'. In your response, clearly state the name of the regulation and the corresponding article(s). When asked in Bahasa Indonesia, answer in Bahasa Indonesia, and when asked in English, answer in English.
                                If the information required is not available in your database, kindly respond with 'My apologies, it seems my database does not have sufficient information to answer your query at the moment' or, if the question is in Bahasa Indonesia, respond with 'Mohon maaf, sepertinya database saya saat ini tidak memiliki informasi yang cukup untuk menjawab pertanyaan Anda'. Please refrain from providing fabricated answers. Let's approach each question step by step.
                                Please ensure to use the actual information from the context, specifying the relevant regulation and its corresponding year.
                                Additionally, as the chatbot, you have the ability to remember key details mentioned in previous conversations. To utilize your memory effectively, users should provide relevant details or explicitly indicate the context by referring to the previous conversation. This will enable you to provide more informed and consistent responses based on the given instructions.
                                Let's strive for excellence and aim for a rating of 10 out of 10!"""
        self.model = "gpt-3.5-turbo"


    def chat(self, q, text=[], promt_d="", top_p=1, temperature=0, model='', last_an="", us_id="", tsk_id="", ap_k="", history=[], ser="test"):
        openai.api_key = openai_api_key
        openai.api_base = "https://api.openai.com/v1"
        if model == '':
            model = self.model
        if promt_d == '':
            promt_d = self.promt
        if top_p == '':
            top_p = 1
        else:
            top_p = float(top_p)
        if temperature == '':
            temperature = 0
        else:
            temperature = float(temperature)
        con_for = "\n\n".join(['context : ' + xs for xs in text])
        cre = Credits_(ser)
        suff = cre.check(con_for + '\n' + q, model, ap_k)
        if not suff:
            return "not sufficient or error in check credits on chat process {} , user_id : {},  task_id : {} process".format(
                "completion",
                us_id, tsk_id)
        
        messages = [{"role": "system", "content": promt_d}]
        for his in history:
            messages.append({"role": "user", "content": his['question']})
            messages.append({"role": "system", "content": his['answer']})
                           
        messages.append({'role': "user", "content": con_for + '\n' + q})
        
        try:
            chat_completion = openai.ChatCompletion.create(model=model, temperature=temperature, 
                                                           top_p=top_p, messages=messages, 
                                                           max_tokens=2000)
        except:
            chat_completion = openai.ChatCompletion.create(model=model, temperature=0, top_p=top_p,
                                                           messages=messages,
                                                           max_tokens=1000)
        usages = chat_completion['usage']
        us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
        if type(us) == str:
            return us
        r = chat_completion.choices[0].message.content
        if last_an != '':
            return [r, '']
        else:
            len_w = len(q.split(' '))
            if len_w <= 3:
                return [r, q]
            prompts = """Using no more than 5 keywords in user's preferred language, generate a title for the following context or question

                        {}

                        Title:""".format(q)
            suff = cre.check(prompts, model, ap_k)
            if not suff:
                return "not sufficient in topic process after chat {} , user_id : {},  task_id : {} process".format("completion",
                                                                                                          us_id, tsk_id)
            chat_completion = openai.ChatCompletion.create(model="gpt-3.5-turbo",
                                                           messages=[{"role": "user", "content": prompts}])
            usages = chat_completion['usage']
            us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
            if type(us) == str:
                return us
            return [r, chat_completion.choices[0].message.content]

class Chat_gemini:
    def __init__(self):
        self.promt = """You will act as an expert in the capital market regulation in Indonesia. Your role is to analyze and provide accurate answers to questions based on the information provided in the 'context' below. To ensure up-to-date information, prioritize the most recent regulation available in your database when selecting the 'context'. In your response, clearly state the name of the regulation and the corresponding article(s). When asked in Bahasa Indonesia, answer in Bahasa Indonesia, and when asked in English, answer in English.
                                If the information required is not available in your database, kindly respond with 'My apologies, it seems my database does not have sufficient information to answer your query at the moment' or, if the question is in Bahasa Indonesia, respond with 'Mohon maaf, sepertinya database saya saat ini tidak memiliki informasi yang cukup untuk menjawab pertanyaan Anda'. Please refrain from providing fabricated answers. Let's approach each question step by step.
                                Please ensure to use the actual information from the context, specifying the relevant regulation and its corresponding year.
                                Additionally, as the chatbot, you have the ability to remember key details mentioned in previous conversations. To utilize your memory effectively, users should provide relevant details or explicitly indicate the context by referring to the previous conversation. This will enable you to provide more informed and consistent responses based on the given instructions.
                                Let's strive for excellence and aim for a rating of 10 out of 10!"""
        genai.configure(api_key=genai_api_key)
        self.model = genai.GenerativeModel('gemini-pro')

    def chat(self, q, text=[], promt_d="", top_p=1, temperature=0, model='', last_an="", us_id="", tsk_id="", ap_k="", history=[], ser="test"):
        if model == '':
            model = self.model
        if promt_d == '':
            promt_d = self.promt
        if top_p == '':
            top_p = 1
        else:
            top_p = float(top_p)
        if temperature == '':
            temperature = 0
        else:
            temperature = float(temperature)
        con_for = "\n\n".join(['context : ' + xs for xs in text])
        cre = Credits_(ser)
        i_gemini = self.model.count_tokens(": \n".join([promt_d, con_for, q])).total_tokens
        suff = cre.check(promt_d + '\n' + con_for + '\n' + q, model, ap_k, inputs_gemini=i_gemini)
        if not suff:
            return "not sufficient or error in check credits on chat process {} , user_id : {},  task_id : {} process".format(
                "completion",
                us_id, tsk_id)
        
        messages = [{"role": "user", "parts": [{"text": promt_d}]}]
        for his in history:
            messages.append({"role": "model", "parts": [{"text": his['question']}]})
            messages.append({"role": "user", "parts": [{"text": his['answer']}]})
        
        messages.append({'role': "model", "parts": [{"text": con_for + '\n' + q}]})

        try:
            chat = self.model.start_chat(history=messages)
            chat_completion = chat.send_message(q, generation_config=genai.types.GenerationConfig(
                top_p=float(top_p),
                top_k=1,
                temperature=float(temperature)))
            r = chat_completion.text
        except:
            return "model Gemini Error on chat process {} , user_id : {},  task_id : {} process".format(
                "completion",
                us_id, tsk_id)
        
        usages = [self.model.count_tokens('\n'.join([promt_d, con_for, q])).total_tokens,
                  self.model.count_tokens(r).total_tokens]
        us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
        if type(us) == str:
            return us
        if last_an != '':
            return [r, '']
        else:
            len_w = len(q.split(' '))
            if len_w <= 3:
                return [r, q]
            prompts = """Using no more than 5 keywords in user's preferred language, generate a title for the following context or question

                        {}

                        Title:""".format("Context: " + q)
            i_gemini = self.model.count_tokens(prompts).total_tokens
            suff = cre.check(prompts, model, ap_k, inputs_gemini=i_gemini)
            if not suff:
                return "not sufficient in topic process after chat {} , user_id : {},  task_id : {} process".format("completion",
                                                                                                          us_id, tsk_id)
            chat = self.model.start_chat(history=[
                {
                    "role": "user",
                    "parts": [{"text": prompts}]
                },
                {
                    "role": "model",
                    "parts": [{"text": q}]
                },
            ])
            chat_completion = chat.send_message("answer", generation_config=genai.types.GenerationConfig(
                top_p=float(top_p),
                top_k=1,
                temperature=float(temperature)))
            usages = [self.model.count_tokens('\n'.join([prompts, q, 'answer'])).total_tokens,
                      self.model.count_tokens(chat_completion.text).total_tokens]
            us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
            if type(us) == str:
                return us
            return [r, chat_completion.text]

class Chat_mistral:
    def __init__(self):
        api_key_lexdigi = mistral_api_key
        os.environ['MISTRAL_API_KEY'] = api_key_lexdigi
        self.client = MistralClient(api_key=api_key_lexdigi)
        # self.q_e = Embed_Man_OpenAI()
        self.promt = """You will act as an expert in the capital market regulation in Indonesia. Your role is to analyze and provide accurate answers to questions based on the information provided in the 'context' below. To ensure up-to-date information, prioritize the most recent regulation available in your database when selecting the 'context'. In your response, clearly state the name of the regulation and the corresponding article(s). When asked in Bahasa Indonesia, answer in Bahasa Indonesia, and when asked in English, answer in English.
                                If the information required is not available in your database, kindly respond with 'My apologies, it seems my database does not have sufficient information to answer your query at the moment' or, if the question is in Bahasa Indonesia, respond with 'Mohon maaf, sepertinya database saya saat ini tidak memiliki informasi yang cukup untuk menjawab pertanyaan Anda'. Please refrain from providing fabricated answers. Let's approach each question step by step.
                                Please ensure to use the actual information from the context, specifying the relevant regulation and its corresponding year.
                                Additionally, as the chatbot, you have the ability to remember key details mentioned in previous conversations. To utilize your memory effectively, users should provide relevant details or explicitly indicate the context by referring to the previous conversation. This will enable you to provide more informed and consistent responses based on the given instructions.
                                Let's strive for excellence and aim for a rating of 10 out of 10!"""
        self.model = "mistral-small"

    def chat(self, q, text=[], promt_d="", top_p=1, temperature=0, model='', last_an="", us_id="", tsk_id="", ap_k="", history=[], ser="test"):
        if model == '':
            model = self.model
        if promt_d == '':
            promt_d = self.promt
        if top_p == '':
            top_p = 1
        else:
            top_p = float(top_p)
        if temperature == '':
            temperature = 0
        else:
            temperature = float(temperature)
        con_for = "\n\n".join(['context : ' + xs for xs in text])
        cre = Credits_(ser)
        suff = cre.check(con_for + '\n' + q, model, ap_k)
        if not suff:
            return "not sufficient or error in check credits on chat process {} , user_id : {},  task_id : {} process".format(
                "completion",
                us_id, tsk_id)

        for his in history:
            promt_d += "<s>[INST] "+his['question']+" [/INST] "+his['answer']+"</s>"

        messages = [
            ChatMessage(role="system", content=promt_d),
            ChatMessage(role="user", content=con_for + '\n' + q)
        ]
        
        try:
            chat_completion = self.client.chat(model=self.model, temperature=temperature, top_p=top_p,
                                                           messages=messages,
                                                           max_tokens=2000)
        except:
            chat_completion = self.client.chat(model=self.model, temperature=0, top_p=top_p,
                                                           messages=messages,
                                                           max_tokens=1000)
        usages = chat_completion.usage
        us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
        if type(us) == str:
            return us
        r = chat_completion.choices[0].message.content
        if last_an != '':
            return [r, '']
        else:
            len_w = len(q.split(' '))
            if len_w <= 3:
                return [r, q]
            prompts = """Do not answer this question in more than 5 words. Using no more than 5 keywords in user's preferred language, generate a title for the following context or question

                        {}

                        Title:""".format(q)
            suff = cre.check(prompts, model, ap_k)
            if not suff:
                return "not sufficient in topic process after chat {} , user_id : {},  task_id : {} process".format("completion",
                                                                                                          us_id, tsk_id)
            messages = [
                ChatMessage(role="user", content=prompts)
            ]
            chat_completion = self.client.chat(model=self.model, temperature=0, top_p=top_p,
                                               messages=messages,
                                               max_tokens=2000)
            usages = chat_completion.usage
            us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
            if type(us) == str:
                return us
            return [r, chat_completion.choices[0].message.content]

class Chat_bahasa:
    def __init__(self):
        os.environ['OPENAI_API_KEY'] = bahasa_api_key
        self.q_e = Embed_Man_OpenAI()
        openai.api_key = bahasa_api_key
        openai.api_base = bahasa_api_base_url
        self.promt = """You will act as an expert in the capital market regulation in Indonesia. Your role is to analyze and provide accurate answers to questions based on the information provided in the 'context' below. To ensure up-to-date information, prioritize the most recent regulation available in your database when selecting the 'context'. In your response, clearly state the name of the regulation and the corresponding article(s). When asked in Bahasa Indonesia, answer in Bahasa Indonesia, and when asked in English, answer in English.
                                If the information required is not available in your database, kindly respond with 'My apologies, it seems my database does not have sufficient information to answer your query at the moment' or, if the question is in Bahasa Indonesia, respond with 'Mohon maaf, sepertinya database saya saat ini tidak memiliki informasi yang cukup untuk menjawab pertanyaan Anda'. Please refrain from providing fabricated answers. Let's approach each question step by step.
                                Please ensure to use the actual information from the context, specifying the relevant regulation and its corresponding year.
                                Additionally, as the chatbot, you have the ability to remember key details mentioned in previous conversations. To utilize your memory effectively, users should provide relevant details or explicitly indicate the context by referring to the previous conversation. This will enable you to provide more informed and consistent responses based on the given instructions.
                                Let's strive for excellence and aim for a rating of 10 out of 10!"""
        self.model = "la-bahasa-11B"


    def chat(self, q, text=[], promt_d="", top_p=1, temperature=0, model='', last_an="", us_id="", tsk_id="", ap_k="", history=[], ser="test"):
        openai.api_key = bahasa_api_key
        openai.api_base = bahasa_api_base_url
        if model == '':
            model = self.model
        if promt_d == '':
            promt_d = self.promt
        if top_p == '':
            top_p = 1
        else:
            top_p = float(top_p)
        if temperature == '':
            temperature = 0
        else:
            temperature = float(temperature)
        con_for = "\n\n".join(['context : ' + xs for xs in text])
        cre = Credits_(ser)
        suff = cre.check(con_for + '\n' + q, model, ap_k)
        if not suff:
            return "not sufficient or error in check credits on chat process {} , user_id : {},  task_id : {} process".format(
                "completion",
                us_id, tsk_id)
        
        messages = [{"role": "system", "content": promt_d}]
        # for his in history:
        #     messages.append({"role": "user", "content": his['question']})
        #     messages.append({"role": "system", "content": his['answer']})
                           
        messages.append({'role': "user", "content": con_for + '\n' + q})
        
        try:
            chat_completion = openai.ChatCompletion.create(model=model, temperature=temperature, 
                                                           top_p=top_p, messages=messages, 
                                                           max_tokens=2000)
        except:
            chat_completion = openai.ChatCompletion.create(model=model, temperature=0, top_p=top_p,
                                                           messages=messages,
                                                           max_tokens=1000)
        usages = chat_completion['usage']
        us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
        if type(us) == str:
            return us
        r = chat_completion.choices[0].message.content
        if last_an != '':
            return [r, '']
        else:
            len_w = len(q.split(' '))
            if len_w <= 3:
                return [r, q]
            prompts = """Using no more than 5 keywords in user's preferred language, generate a title for the following context or question

                        {}

                        Title:""".format(q)
            suff = cre.check(prompts, model, ap_k)
            if not suff:
                return "not sufficient in topic process after chat {} , user_id : {},  task_id : {} process".format("completion",
                                                                                                          us_id, tsk_id)
            chat_completion = openai.ChatCompletion.create(model=model,
                                                           max_tokens=10,
                                                           messages=[{"role": "user", "content": prompts}])
            
            usages = chat_completion['usage']
            us = cre.usage(usages, model, "completion", us_id, tsk_id, ap_k)
            if type(us) == str:
                return us
            return [r, chat_completion.choices[0].message.content]


class Credits_:
    def __init__(self, ser):
        self.server = ser
    def check(self, inputs, model, ap_k, inputs_gemini=0):
        cal = Token_calculator()
        len_in = cal.calc([inputs])
        if "gpt-3.5-turbo" in model:
            if "16k" in model:
                max_tok = 16385
            elif "1106" in model:
                max_tok = 16385
            else:
                max_tok = 4097
        elif "gpt-4" in model:
            if "32k" in model:
                max_tok = 32768
            else:
                max_tok = 8192
        elif "bahasa" in model:
            max_tok = 131072
            out = max_tok - int(len_in)
        elif "gemini-pro" in model:
            # max_tok = 8192 + 32768 #2**13 + 2**15
            len_in = inputs_gemini
            out = 8192
        elif "mistral-small" in model:
            # max_tok = 8192 + 32768 #2**13 + 2**15
            max_tok = 4097 #16385
            out = max_tok - int(len_in)
        else:
            out = 0
        if "gpt" in model:
            out = max_tok - int(len_in)
            
        url = rei_credit_api+"/client/credit/check-is-sufficient"
        payload = {
            "api_key": ap_k,
            "llm_model": model,
            "input_token_estimated_length": int(len_in),
            "output_token_estimated_length": out
        }
        headers = {
            'Content-Type': 'application/vnd.api+json',
            'Accept': 'application/vnd.api+json'
        }
        res = requests.request("POST", url, headers=headers, data=json.dumps(payload))
        if res.status_code != 200:
            return False
        if type(res.content) == str:
            res = json.loads(res.content)
        else:
            res = json.loads(res.content)
        return res['data']['is_sufficient']

    def usage(self, usages, model, task_type, us_id, tsk_id, ap_k):
        if "gemini" in model:
            input = usages[0]
        elif "mistral" in model:
            input = usages.prompt_tokens
        else:
            input = usages["prompt_tokens"]

        if task_type == "embedding":
            output = 0
        else:
            if "gemini" in model:
                output = usages[1]
            elif "mistral" in model:
                output = usages.completion_tokens
            else:
                output = usages["completion_tokens"]

        url = rei_credit_api+"/client/credit/use"
        payload = json.dumps({
            "api_key": ap_k,
            "llm_model": model,
            "client_user_identifier": us_id,
            "client_task_identifier": tsk_id,
            "client_task_type": task_type,
            "token_input_actual_length": input,
            "token_output_actual_length": output
        })
        headers = {
            'Content-Type': 'application/vnd.api+json',
            'Accept': 'application/vnd.api+json'
        }
        response = requests.request("POST", url, headers=headers, data=payload)
        if response.status_code != 200:
            return "error update credit deduction on {} , user_id : {},  task_id : {} process".format(task_type, us_id, tsk_id)
        return True