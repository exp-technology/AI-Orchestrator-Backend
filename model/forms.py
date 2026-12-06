from flask_wtf import FlaskForm
from wtforms import DecimalField, DateTimeField, StringField, PasswordField, BooleanField, SubmitField, HiddenField, SelectField, TextAreaField
from flask_wtf.file import FileField, FileRequired
from wtforms.fields.html5 import DateTimeLocalField
from wtforms.validators import ValidationError, DataRequired, Email, EqualTo
from model.database import User
import datetime

class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    remember_me = BooleanField('Remember Me')
    submit = SubmitField('Login')


class GenerateTest(FlaskForm):
    submit = SubmitField('Generate Test Key')

class GenerateFRelease(FlaskForm):
    submit = SubmitField('Generate Release Key')

class RegistrationForm(FlaskForm):
    nama = StringField('Nama', validators=[DataRequired()])
    username = StringField('Username', validators=[DataRequired()])
    email = StringField('Email', validators=[DataRequired(), Email()])
    role = SelectField('Role', choices=[("0", 'Admin'), ("1", 'User')], default=1)
    password = PasswordField('Password')
    submit = SubmitField('Submit')

    def validate_username(self, username):
        user = User.query.filter_by(username=username.data).first()
        if user is not None:
            raise ValidationError('Please use a different username.')
    
    def validate_email(self, email):
        user = User.query.filter_by(email=email.data).first()
        if user is not None:
            raise ValidationError('Please use a different email address.')


class UpdateUserForm(FlaskForm):
    nama = StringField('Nama')
    username = StringField('Username')
    email = StringField('Email')
    role = SelectField('Role', choices=[("0", 'Admin'), ("1", 'User')], default=1)
    password = PasswordField('Password')
    submit = SubmitField('Simpan')



