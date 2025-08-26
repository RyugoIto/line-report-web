import os
from fastapi import FastAPI, File, Form, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from analyzer import analyze, render_d3_html_string
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/analyze", response_class=HTMLResponse)
async def do_analyze(
    request: Request,
    chat_file: UploadFile = File(...),
    self_name: str = Form(None),
    date_from: str = Form(None),
    date_to: str = Form(None),
    model: str = Form("gpt-4o-mini"),
):
    text = (await chat_file.read()).decode("utf-8", errors="ignore")
    data, total_msgs = analyze(text, date_from or None, date_to or None, self_name or None, model=model)
    js_data = render_d3_html_string(data, total_msgs)
    html = templates.get_template("report.html").render({"request": request})
    html = html.replace("__DATA_PLACEHOLDER__", js_data)
    return HTMLResponse(content=html, status_code=200)
