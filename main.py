from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel
from pyexpat import features

student_app = FastAPI()

model = joblib.load('model (2).pkl')
scaler = joblib.load('scaler (3).pkl')

class StudentSchema(BaseModel):
    gender: str
    race_ethnicity: str
    parental_education: str
    lunch: str
    test_preparation: str
    math_score: int
    reading_score: int

@student_app.post('/predict/')
async def predict(student: StudentSchema):
    student_dict = student.dict()

    new_gender = student_dict.pop('gender')

    gender1or_0 = [
        1 if  new_gender == 'male' else 0
    ]

    new_race = student_dict.pop('race_ethnicity')

    race1or_0 = [
        1 if new_race == 'group B' else 0,
        1 if new_race == 'group A' else 0,
        1 if new_race == 'group C' else 0,
        1 if new_race == 'group E' else 0,
    ]

    new_parental = student_dict.pop('parental_education')

    parent1_0 = [
        1 if new_race == "bachelor's degree" else 0,
        1 if new_race == 'high school' else 0,
        1 if new_race == "master's degree" else 0,
        1 if new_race == 'some college' else 0,
        1 if new_race == 'some high school' else 0,

    ]

    new_lunch = student_dict.pop('lunch')

    lunch1_0 = [
        1 if new_lunch == 'standard' else 0,
    ]

    new_test = student_dict.pop('test_preparation')

    test1_0 = [
        1 if new_test == 'none' else 0,
    ]

    features = list(student_dict.values()) + gender1or_0 + race1or_0 + parent1_0 + lunch1_0 + test1_0

    scaled_data = scaler.transform([features])
    print(model.predict(scaled_data))
    pred = model.predict(scaled_data)[0]
    return {'predict': round(pred, 2)}

if __name__ == '__main__':
    uvicorn.run(student_app, host='127.0.0.1', port=8001)
