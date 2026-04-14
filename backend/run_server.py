#!/usr/bin/env python3
"""Start the FastAPI backend server"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
