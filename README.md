# ScamShield Edge

> 2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類參賽專案  
> 專為一般消費級筆電（NVIDIA RTX 3050 4 GB VRAM）設計的**離線輕量化多模態反詐騙與 AI 偽造即時守護系統**。

## 核心特色
- **100% 離線輕量化推論（Edge AI）**：透過 ONNX Runtime + DirectML 在一般 4 GB 顯卡筆電即時加速，視訊、語音與聊天截圖無需上傳雲端，兼顧零隱私外洩與零雲端 API 成本。
- **多模態異常偵測**：整合影像偽造偵測（Deepfake）、語音偽造偵測與繁體中文截圖 OCR。
- **Agentic AI 自主查證代理**：自動拆解詐騙話術、比對可疑網域特徵、跨模態融合風險評分並輸出白話防禦報告。

## 快速啟動（W1 原型）

```powershell
# 啟動獨立虛擬環境
.\.venv\Scripts\Activate.ps1

# 執行 RTX 3050 GPU vs CPU 輕量化推論實測
python scripts/benchmark_gpu.py

# 啟動本機 FastAPI 服務
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## 專案文件
- [零漏項合規與交件清單](./COMPLIANCE_CHECKLIST.md)
- [10 週開發藍圖與系統架構](./ROADMAP_AND_ARCHITECTURE.md)
