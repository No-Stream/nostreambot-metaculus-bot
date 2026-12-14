"""Construct provider errors from offline AskNews responses."""

import httpx
from asknews_sdk.errors import APIError
from asknews_sdk.response import APIResponse


def asknews_error(error_type: type[APIError], detail: str, *, code: int | None = None) -> APIError:
    code = error_type.code if code is None else code
    response = httpx.Response(
        code // 1000,
        request=httpx.Request("POST", "https://api.asknews.app/v1/news/search"),
        json={"code": code, "detail": detail},
    )
    return error_type(APIResponse.from_httpx_response(response), detail=detail, code=code)
