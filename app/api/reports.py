from typing import Optional, List
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path

from app.services.report_generator import generate_html_report
from app.config import settings

router = APIRouter(prefix="", tags=["Reports"])

class ReportGenerateRequest(BaseModel):
    sections: Optional[List[str]] = None

@router.post("/{dataset_id}/generate")
def create_report(dataset_id: str, req: ReportGenerateRequest):
    """Generates comprehensive HTML report covering overview, quality, cleaning, hypotheses and models."""
    try:
        report = generate_html_report(dataset_id, req.sections)
        return {"success": True, "report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/download/{report_id}")
def download_report(report_id: str):
    """Downloads previously generated HTML report file."""
    file_path = settings.STORAGE_PATH / "reports" / f"{report_id}.html"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Requested report file does not exist")
    return FileResponse(path=str(file_path), media_type="text/html", filename=f"DataSense_Report_{report_id}.html")
