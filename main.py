import joblib
import numpy as np
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel


model = joblib.load('model_tit.pkl')
scaler = joblib.load('scaler_tit.pkl')

titanic_app = FastAPI()

class TitanicSchema(BaseModel):
    Pclass: int
    Sex: str
    Age: int
    Fare: float
    FamilySize: int
    Embarked: str

@titanic_app.post('/predict')
async def titanic_predict(titanic: TitanicSchema):
    titanic_data = titanic.dict()

    new_gender = titanic_data.pop('Sex')
    gender_1_0 = [
        1 if new_gender == 'female' else 0
    ]

    new_embarked = titanic_data.pop('Embarked')
    embarked_1_0 = [
        1 if new_embarked == 'Q' else 0,
        1 if new_embarked == 'S' else 0,
    ]

    data = list(titanic_data.values()) + gender_1_0 + embarked_1_0
    data = np.array(data).reshape(1, -1)
    scaled_data = scaler.transform(data)
    pred = model.predict(scaled_data)[0]
    pred_label = {1: 'Alive' , 0: 'Died'}
    return {'Person': pred_label[pred]}


if __name__ == '__main__':
    uvicorn.run(titanic_app, host='127.0.0.1', port=8003)
