import argparse
import os
import uvicorn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")))
    args = parser.parse_args()
    uvicorn.run("api_server:app", host="0.0.0.0", port=args.port, proxy_headers=True)


if __name__ == "__main__":
    main()
