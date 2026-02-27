import pytest
from unittest.mock import MagicMock, AsyncMock
from fastapi import HTTPException, Request

from fastapi_mcp.auth.tool_auth import (
    ToolAuthorizer,
    ToolAuthConfig,
    ToolPermission,
    require_roles,
    require_scopes,
)


class TestToolPermission:
    def test_basic_permission(self):
        perm = ToolPermission(tool_name="test_tool", allowed_roles=["admin"])
        assert perm.tool_name == "test_tool"
        assert perm.allowed_roles == ["admin"]

    def test_permission_with_scopes(self):
        perm = ToolPermission(tool_name="test_tool", allowed_scopes=["read:items"])
        assert perm.allowed_scopes == ["read:items"]

    def test_permission_with_custom_check(self):
        def custom_fn(claims, tool_name):
            return claims.get("is_premium", False)

        perm = ToolPermission(tool_name="test_tool", custom_check=custom_fn)
        assert perm.custom_check is not None


class TestToolAuthConfig:
    def test_default_config(self):
        config = ToolAuthConfig()
        assert config.jwt_algorithm == "HS256"
        assert config.roles_claim == "roles"
        assert config.scopes_claim == "scope"
        assert config.deny_by_default is True

    def test_custom_config(self):
        config = ToolAuthConfig(
            jwt_secret="secret",
            issuer="https://issuer.com",
            audience="my-api",
            roles_claim="permissions",
        )
        assert config.jwt_secret == "secret"
        assert config.issuer == "https://issuer.com"
        assert config.roles_claim == "permissions"

    def test_deny_by_default_can_be_disabled(self):
        config = ToolAuthConfig(deny_by_default=False)
        assert config.deny_by_default is False


class TestToolAuthorizer:
    def test_add_permission(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        perm = ToolPermission(tool_name="delete_item", allowed_roles=["admin"])
        auth.add_permission(perm)
        assert auth.get_permission("delete_item") == perm

    def test_remove_permission(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        perm = ToolPermission(tool_name="delete_item", allowed_roles=["admin"])
        auth.add_permission(perm)
        auth.remove_permission("delete_item")
        assert auth.get_permission("delete_item") is None

    def test_authorize_tool_no_permission_defined_default_denies(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        with pytest.raises(HTTPException) as exc:
            auth.authorize_tool("any_tool", {})
        assert exc.value.status_code == 403

    def test_authorize_tool_allow_by_default_when_disabled(self):
        auth = ToolAuthorizer(config=ToolAuthConfig(deny_by_default=False))
        assert auth.authorize_tool("any_tool", {}) is True

    def test_authorize_tool_deny_by_default_blocks_undefined(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        with pytest.raises(HTTPException) as exc:
            auth.authorize_tool("undefined_tool", {})
        assert exc.value.status_code == 403
        assert "no permission defined" in exc.value.detail

    def test_authorize_tool_deny_by_default_allows_defined(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        auth.add_permission(ToolPermission(tool_name="allowed_tool"))
        assert auth.authorize_tool("allowed_tool", {}) is True

    def test_authorize_tool_deny_by_default_with_roles(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        auth.add_permission(ToolPermission(tool_name="admin_tool", allowed_roles=["admin"]))
        assert auth.authorize_tool("admin_tool", {"roles": ["admin"]}) is True
        with pytest.raises(HTTPException) as exc:
            auth.authorize_tool("admin_tool", {"roles": ["user"]})
        assert exc.value.status_code == 403

    def test_authorize_tool_with_valid_role(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        auth.add_permission(ToolPermission(tool_name="delete_item", allowed_roles=["admin"]))
        claims = {"roles": ["admin", "user"]}
        assert auth.authorize_tool("delete_item", claims) is True

    def test_authorize_tool_with_invalid_role(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        auth.add_permission(ToolPermission(tool_name="delete_item", allowed_roles=["admin"]))
        claims = {"roles": ["user"]}
        with pytest.raises(HTTPException) as exc:
            auth.authorize_tool("delete_item", claims)
        assert exc.value.status_code == 403

    def test_authorize_tool_with_valid_scope(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        auth.add_permission(ToolPermission(tool_name="create_item", allowed_scopes=["write:items"]))
        claims = {"scope": "read:items write:items"}
        assert auth.authorize_tool("create_item", claims) is True

    def test_authorize_tool_with_invalid_scope(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        auth.add_permission(ToolPermission(tool_name="create_item", allowed_scopes=["write:items"]))
        claims = {"scope": "read:items"}
        with pytest.raises(HTTPException) as exc:
            auth.authorize_tool("create_item", claims)
        assert exc.value.status_code == 403

    def test_authorize_tool_with_custom_check(self):
        def is_premium(claims, tool_name):
            return claims.get("is_premium", False)

        auth = ToolAuthorizer(config=ToolAuthConfig())
        auth.add_permission(ToolPermission(tool_name="premium_tool", custom_check=is_premium))

        assert auth.authorize_tool("premium_tool", {"is_premium": True}) is True

        with pytest.raises(HTTPException):
            auth.authorize_tool("premium_tool", {"is_premium": False})

    def test_extract_token(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {"authorization": "Bearer test-token"}
        token = auth._extract_token(mock_request)
        assert token == "test-token"

    def test_extract_token_missing(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}
        token = auth._extract_token(mock_request)
        assert token is None

    def test_get_roles_from_list(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        claims = {"roles": ["admin", "user"]}
        roles = auth._get_roles(claims)
        assert roles == {"admin", "user"}

    def test_get_roles_from_string(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        claims = {"roles": "admin"}
        roles = auth._get_roles(claims)
        assert roles == {"admin"}

    def test_get_scopes_from_string(self):
        auth = ToolAuthorizer(config=ToolAuthConfig())
        claims = {"scope": "read:items write:items"}
        scopes = auth._get_scopes(claims)
        assert scopes == {"read:items", "write:items"}

    def test_default_permissions_in_config(self):
        config = ToolAuthConfig(
            default_permissions=[
                ToolPermission(tool_name="delete_item", allowed_roles=["admin"]),
                ToolPermission(tool_name="create_item", allowed_scopes=["write:items"]),
            ]
        )
        auth = ToolAuthorizer(config=config)
        assert auth.get_permission("delete_item") is not None
        assert auth.get_permission("create_item") is not None


class TestDenyByDefaultWarning:
    def test_warning_logged_when_deny_by_default_false(self, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            ToolAuthorizer(config=ToolAuthConfig(deny_by_default=False))
        assert "deny_by_default is False" in caplog.text
        assert "better security" in caplog.text

    def test_no_warning_when_deny_by_default_true(self, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            ToolAuthorizer(config=ToolAuthConfig(deny_by_default=True))
        assert "deny_by_default is False" not in caplog.text


class TestHelperFunctions:
    def test_require_roles(self):
        perm = require_roles("admin", "superuser")
        assert perm.allowed_roles == ["admin", "superuser"]

    def test_require_scopes(self):
        perm = require_scopes("read:items", "write:items")
        assert perm.allowed_scopes == ["read:items", "write:items"]


@pytest.mark.asyncio
async def test_verify_missing_token():
    auth = ToolAuthorizer(config=ToolAuthConfig(jwt_secret="secret"))
    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}

    with pytest.raises(HTTPException) as exc:
        await auth.verify(mock_request)
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_decode_token_with_hs256():
    pytest.importorskip("jwt")
    import jwt as pyjwt

    secret = "test-secret"
    token = pyjwt.encode({"sub": "user123", "roles": ["admin"]}, secret, algorithm="HS256")

    auth = ToolAuthorizer(config=ToolAuthConfig(jwt_secret=secret))
    claims = await auth.decode_token(token)
    assert claims["sub"] == "user123"
    assert claims["roles"] == ["admin"]


@pytest.mark.asyncio
async def test_decode_token_expired():
    pytest.importorskip("jwt")
    import jwt as pyjwt
    import time

    secret = "test-secret"
    token = pyjwt.encode({"sub": "user123", "exp": int(time.time()) - 100}, secret, algorithm="HS256")

    auth = ToolAuthorizer(config=ToolAuthConfig(jwt_secret=secret))
    with pytest.raises(HTTPException) as exc:
        await auth.decode_token(token)
    assert exc.value.status_code == 401
    assert "expired" in exc.value.detail.lower()
