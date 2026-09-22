import os
import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Create a global Redis client with connection pooling
redis_client = redis.from_url(REDIS_URL, decode_responses=True)

def get_redis():
    return redis_client