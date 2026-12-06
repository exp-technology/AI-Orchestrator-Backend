import os

basedir = os.path.abspath(os.path.dirname(__file__))
project_dir = os.getcwd()
database_file = "sqlite:///{}".format(os.path.join(project_dir, "db/db.db"))


class Config(object):
    DEBUG = False
    TESTING = False
    WTF_CSRF_ENABLED = False
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'you-will-never-guess'
 
    POSTS_PER_PAGE = 10
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOADED_PHOTOS_DEST = os.getcwd()
    APPLICATION_ROOT = os.getcwd()
    UPLOADS_DEFAULT_DEST = 'static'
    UPLOAD_FOLDER = 'db' 
    JSON_SORT_KEYS = False
    SQLALCHEMY_DATABASE_URI = database_file
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    REQUEST_STATS_WINDOW = 15


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    pass


class TestingConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = 'sqlite://'
    CELERY_CONFIG = {'CELERY_ALWAYS_EAGER': True}
    SOCKETIO_MESSAGE_QUEUE = None


config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig
}
