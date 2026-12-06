__author__ = "Mas Bon"
__email__ = "ruviotechnology@gmail.com"

import os, json, logging
from sqlalchemy_utils.functions import database_exists as de
from flask_wtf.csrf import CSRFProtect
from flask import Flask, request
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from config.config import *
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy
from dotenv import load_dotenv
load_dotenv()



__basedir__ = os.path.abspath(os.path.dirname(__file__))
database_file = database_file
rootdir = project_dir

app = Flask(__name__)
app.config.from_object(Config)
config = app.config
login = LoginManager(app)
app.url_map.strict_slashes = False

login.login_view = 'login'
db = SQLAlchemy(app)
migrate = Migrate(app, db)
token = "khsgrsjkrgfjeswr"
# print(request.host_url)
# try:
from model import database
# from routes import base_routes, mhs_routes
database = database
# routes = routes
    # print('ok')
# except:
#     pass

# __all__ = ["routes","database","config", "app"]

app_env = os.getenv('app_env') or "production"
rei_credit_api  = os.getenv('rei_credit_api') or "https://api.re-i.ai/api"
token = os.getenv('token')
openai_api_key  = os.getenv('openai_api_key')
mistral_api_key = os.getenv('mistral_api_key')
genai_api_key   = os.getenv('genai_api_key')
bahasa_api_key   = os.getenv('bahasa_api_key')
bahasa_api_base_url   = os.getenv('bahasa_api_base_url')
