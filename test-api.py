import requests

url = "https://8000-dep-01k4qt754ttmzbta6jp1fk7m2v-d.cloudspaces.litng.ai/"
s = requests.Session()
s.headers.update({"Authorization": "Bearer 4326ff8f-326b-4464-a103-dc7c493b85cf"})
response = s.get(url)
print(response.content)

url = "https://8000-dep-01k4qt754ttmzbta6jp1fk7m2v-d.cloudspaces.litng.ai/refresh_cameras"
s = requests.Session()
s.headers.update({"Authorization": "Bearer 4326ff8f-326b-4464-a103-dc7c493b85cf"})
response = s.post(url)
print(response.content)