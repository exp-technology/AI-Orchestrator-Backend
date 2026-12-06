import json
from settings import db
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import UserMixin
from uuid import uuid4
from settings import login


def myuuid():
    return str(uuid4())


class User(UserMixin, db.Model):
    __tablename__ = 'user'
    user_id = db.Column(db.Integer(), primary_key=True, autoincrement=True)
    username = db.Column(db.String(64), index=True, unique=True)
    email = db.Column(db.String(120), index=True)
    password_hash = db.Column(db.String(128))
    name = db.Column(db.String(128))
    role = db.Column(db.Integer, default=1)
    token = db.Column(db.String(128), nullable=True, unique=True, default=myuuid())

    def __repr__(self):
        return self.to_dict()

    def get_id(self):
        return self.user_id

    def to_dict(self, *args, **kwargs):
        return {
            'id': self.user_id,
            'username': self.username,
            'email': self.email,
            'name': self.name,
            'role': self.role,
            'token': self.token,
            'user': True,
        }

    def get_token(self):
        return self.token

    def is_admin(self):
        if self.role < 1:
            return True
        else:
            return False

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def set_username(self, username):
        self.username = username

    def set_email(self, email):
        self.email = email


class Auth(db.Model):
    auth_id = db.Column(db.Integer(), primary_key=True, autoincrement=True)
    user_id = db.Column(db.Integer(), nullable=True)
    auth_key = db.Column(db.String(500), default=myuuid())
    test_mode = db.Column(db.Integer(), default=0)

    def mode_test(self):
        if self.test_mode > 0:
            return True
        else:
            return False


class Document(db.Model):
    __tablename__ = 'document'

    doc_id = db.Column(db.Integer(), primary_key=True, autoincrement=True)
    user_id = db.Column(db.Integer(), nullable=True)
    file_name = db.Column(db.String(500), nullable=True)
    data = db.Column(db.Text(), nullable=True)
    aoa = db.Column(db.Text(), nullable=True)
    cap = db.Column(db.Text(), nullable=True)
    shd = db.Column(db.Text(), nullable=True)
    text = db.Column(db.Text(), nullable=True)
    created_date = db.Column('created_date', db.DateTime, default=db.func.now())
    updated_date = db.Column('updated_date', db.DateTime, default=db.func.now(), onupdate=db.func.now())

    def get_aoa(self):
        return json.dumps(self.aoa)

    def get_cap(self):
        return json.dumps(self.cap)

    def get_shd(self):
        return json.dumps(self.shd)

    def get_data(self):
        return json.dumps(self.data)


@login.user_loader
def load_user(id):
    return User.query.get(id)
