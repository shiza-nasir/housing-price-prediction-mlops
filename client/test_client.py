import argparse
import time
import requests


parser = argparse.ArgumentParser()

parser.add_argument(
    "--base-url",
    default="http://127.0.0.1:8000"
)

args = parser.parse_args()

BASE_URL = args.base_url.rstrip("/")

results = []


def run_test(name, method, endpoint, expected_status, **kwargs):

    start = time.perf_counter()

    try:
        response = requests.request(
            method,
            BASE_URL + endpoint,
            timeout=20,
            **kwargs
        )

        latency = (time.perf_counter() - start) * 1000

        passed = response.status_code == expected_status

        results.append({
            "name": name,
            "status": response.status_code,
            "latency": latency,
            "passed": passed
        })

        print(
            f"{'PASS' if passed else 'FAIL'} | "
            f"{name} | "
            f"HTTP {response.status_code} | "
            f"{latency:.2f} ms"
        )

        return response

    except requests.RequestException as error:

        results.append({
            "name": name,
            "status": "ERROR",
            "latency": 0,
            "passed": False
        })

        print(f"FAIL | {name} | {error}")

        return None


valid_record = {
    "MedInc": 8.5,
    "HouseAge": 30,
    "AveRooms": 5,
    "AveBedrms": 1,
    "Population": 1000,
    "AveOccup": 3,
    "Latitude": 37.8,
    "Longitude": -122.4
}


print("\nPROPVAL API AUTOMATED TESTS")
print("=" * 60)


run_test(
    "Health check",
    "GET",
    "/health",
    200
)


run_test(
    "Model information",
    "GET",
    "/model/info",
    200
)


for number in range(1, 4):

    run_test(
        f"Valid prediction {number}",
        "POST",
        "/predict",
        200,
        json=valid_record
    )


invalid_record = valid_record.copy()
invalid_record["MedInc"] = 0


run_test(
    "Invalid prediction",
    "POST",
    "/predict",
    422,
    json=invalid_record
)


batch_payload = {
    "records": [
        valid_record,
        {
            **valid_record,
            "MedInc": 6.2
        },
        {
            **valid_record,
            "MedInc": 4.5
        }
    ]
}


run_test(
    "Batch prediction",
    "POST",
    "/predict/batch",
    200,
    json=batch_payload
)


run_test(
    "Serving and batch statistics",
    "GET",
    "/stats",
    200
)


run_test(
    "Champion model reload",
    "POST",
    "/model/reload",
    200
)


print("\n" + "=" * 60)
print("FINAL TEST SUMMARY")
print("=" * 60)


passed = sum(
    result["passed"]
    for result in results
)

failed = len(results) - passed

print(f"Total tests: {len(results)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")

if failed == 0:
    print("\nALL TESTS PASSED")
else:
    print("\nSOME TESTS FAILED")