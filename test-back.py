import requests

url = 'https://drifters.runasp.net/api/Home/rtsp'

auth_token = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vc2NoZW1hcy54bWxzb2FwLm9yZy93cy8yMDA1LzA1L2lkZW50aXR5L2NsYWltcy9uYW1laWRlbnRpZmllciI6IjkwNzM0ZWM1LTMyYmEtNDlmYS1iNWYxLTczMDE3N2I0NzAyZiIsImh0dHA6Ly9zY2hlbWFzLnhtbHNvYXAub3JnL3dzLzIwMDUvMDUvaWRlbnRpdHkvY2xhaW1zL25hbWUiOiJtMDdhbWVkIiwiaHR0cDovL3NjaGVtYXMubWljcm9zb2Z0LmNvbS93cy8yMDA4LzA2L2lkZW50aXR5L2NsYWltcy9yb2xlIjoiTWFuYWdlciIsImp0aSI6ImNjY2I2MWJiLTJkODktNGJiOS1hMTEyLTQyYjMyMzM0Y2ZiMyIsImV4cCI6MTc4OTE0MDc1MSwiaXNzIjoiaHR0cHM6Ly9sb2NhbGhvc3Q6NzA0MC8iLCJhdWQiOiJodHRwczovL2xvY2FsaG9zdDo3MDQwLyJ9.arCOkVuxgqI4o36aZH4WeBdO66H69JwtPl_59MuKH0Q'

headers = {
    'Authorization': f'Bearer {auth_token}'
}

response = requests.get(url)

print(f"Status Code: {response.status_code}")
if response.status_code == 200:
    data = response.json()
    print("Response Data:", data)
else:
    print(f"Error: {response.status_code}")
