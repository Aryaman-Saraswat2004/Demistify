from pyngrok import ngrok
import uvicorn
import pyngrok.exception

PORT = 8000

try:
    public_url = ngrok.connect(PORT)
    print(f"\n🚀 Public FastAPI URL: {public_url}\n")
except pyngrok.exception.PyngrokNgrokHTTPError as e:
    print(f"\n⚠️ Could not open ngrok tunnel: {e}")
    print(f"Starting server locally only.\n")

uvicorn.run("main:app", host="0.0.0.0", port=PORT)
