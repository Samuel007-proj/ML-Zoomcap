"""Test the prediction endpoint from the command line (works on Vercel and locally).

Usage:
    python client_test.py https://your-app.vercel.app --url http://bit.ly/mlbookcamp-pants
    python client_test.py https://your-app.vercel.app --image t-shirt.jpg
    python client_test.py http://127.0.0.1:5000 --image pants.jpg
"""

import argparse
import base64
import json
from pathlib import Path
from urllib import request as urlrequest


def main():
    parser = argparse.ArgumentParser(description="Test the clothing classifier endpoint")
    parser.add_argument("base_url", help="App base URL, e.g. https://your-app.vercel.app")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="Public image URL to classify")
    group.add_argument("--image", help="Path to a local image file (sent as base64)")
    args = parser.parse_args()

    if args.image:
        payload = {"image": base64.b64encode(Path(args.image).read_bytes()).decode()}
    else:
        payload = {"url": args.url}

    endpoint = args.base_url.rstrip("/") + "/api/predict"
    req = urlrequest.Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode())

    print(f"Endpoint: {endpoint}")
    print(f"Top:      {result['top']['class']} ({result['top']['probability']:.2%})")
    print("Logits:")
    for name, value in result["predictions"].items():
        print(f"  {name:12s} {value: .4f}")


if __name__ == "__main__":
    main()
