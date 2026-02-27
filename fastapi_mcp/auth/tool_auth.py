"""
Tool-specific authorization for FastAPI-MCP.

Provides JWT-based authentication and RBAC (Role-Based Access Control)
for individual MCP tools.
"""

from typing import Any, Callable, Dict, List, Optional, Set, Union
from typing_extensions import Annotated, Doc
from pydantic import BaseModel
from fastapi import HTTPException, Request, status
import logging


logger = logging.getLogger(__name__)


class ToolPermission(BaseModel):
    """Permission configuration for a specific tool."""

    tool_name: Annotated[str, Doc("The name of the tool this permission applies to")]
    allowed_roles: Annotated[
        Optional[List[str]],
        Doc("List of roles that can access this tool. None means all roles allowed."),
    ] = None
    allowed_scopes: Annotated[
        Optional[List[str]],
        Doc("List of OAuth scopes required for this tool. None means no specific scope required."),
    ] = None
    custom_check: Annotated[
        Optional[Callable[[Dict[str, Any], str], bool]],
        Doc("Custom authorization function. Receives (claims, tool_name) and returns bool."),
    ] = None

    class Config:
        arbitrary_types_allowed = True


class ToolAuthConfig(BaseModel):
    """Configuration for tool-specific authorization."""

    jwt_secret: Annotated[
        Optional[str],
        Doc("Secret key for JWT verification (HS256). Use jwks_url for RS256."),
    ] = None
    jwt_algorithm: Annotated[str, Doc("JWT signing algorithm")] = "HS256"
    jwks_url: Annotated[
        Optional[str],
        Doc("URL to fetch JWKS for RS256 verification"),
    ] = None
    issuer: Annotated[
        Optional[str],
        Doc("Expected JWT issuer for validation"),
    ] = None
    audience: Annotated[
        Optional[str],
        Doc("Expected JWT audience for validation"),
    ] = None
    roles_claim: Annotated[
        str,
        Doc("JWT claim containing user roles"),
    ] = "roles"
    scopes_claim: Annotated[
        str,
        Doc("JWT claim containing user scopes"),
    ] = "scope"
    default_permissions: Annotated[
        Optional[List[ToolPermission]],
        Doc("Default permissions for tools"),
    ] = None
    deny_by_default: Annotated[
        bool,
        Doc(
            "When True (default), denies access to tools without explicit permissions. "
            "When False, allows access to tools without defined permissions (less secure)."
        ),
    ] = True

    class Config:
        arbitrary_types_allowed = True


class ToolAuthorizer:
    """
    Handles tool-specific authorization with JWT and RBAC support.

    Example:
        ```python
        from fastapi_mcp.auth.tool_auth import ToolAuthorizer, ToolAuthConfig, ToolPermission

        auth = ToolAuthorizer(
            config=ToolAuthConfig(
                jwt_secret="your-secret",
                default_permissions=[
                    ToolPermission(tool_name="delete_item", allowed_roles=["admin"]),
                    ToolPermission(tool_name="create_item", allowed_scopes=["write:items"]),
                ]
            )
        )

        # Use with FastApiMCP
        mcp = FastApiMCP(app, auth_config=AuthConfig(dependencies=[Depends(auth.verify)]))
        ```
    """

    def __init__(
        self,
        config: Annotated[ToolAuthConfig, Doc("Tool authorization configuration")],
    ):
        self.config = config
        self._permissions: Dict[str, ToolPermission] = {}
        self._jwks_public_key: Optional[Any] = None

        if not config.deny_by_default:
            logger.warning(
                "ToolAuthorizer: deny_by_default is False. "
                "Tools without explicit permissions will be accessible to all authenticated users. "
                "Consider setting deny_by_default=True for better security."
            )

        if config.default_permissions:
            for perm in config.default_permissions:
                self._permissions[perm.tool_name] = perm

    def add_permission(self, permission: ToolPermission) -> None:
        """Add or update a tool permission."""
        self._permissions[permission.tool_name] = permission

    def remove_permission(self, tool_name: str) -> None:
        """Remove a tool permission."""
        self._permissions.pop(tool_name, None)

    def get_permission(self, tool_name: str) -> Optional[ToolPermission]:
        """Get permission for a specific tool."""
        return self._permissions.get(tool_name)

    async def _get_jwks_key(self) -> Any:
        """Fetch and cache JWKS public key."""
        if self._jwks_public_key is not None:
            return self._jwks_public_key

        if not self.config.jwks_url:
            return None

        import httpx

        async with httpx.AsyncClient() as client:
            response = await client.get(self.config.jwks_url)
            if response.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Failed to fetch JWKS",
                )
            jwks_data = response.json()

        try:
            import jwt
            from jwt import PyJWKClient

            jwks_client = PyJWKClient(self.config.jwks_url)
            self._jwks_public_key = jwks_client
            return self._jwks_public_key
        except ImportError:
            logger.warning("PyJWT not installed. JWKS verification disabled.")
            return None

    def _extract_token(self, request: Request) -> Optional[str]:
        """Extract JWT token from Authorization header."""
        auth_header = request.headers.get("authorization", "")
        if not auth_header.startswith("Bearer "):
            return None
        return auth_header.split(" ", 1)[1]

    async def decode_token(self, token: str) -> Dict[str, Any]:
        """Decode and verify JWT token."""
        try:
            import jwt
        except ImportError:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="PyJWT not installed",
            )

        try:
            if self.config.jwks_url:
                jwks_client = await self._get_jwks_key()
                if jwks_client:
                    signing_key = jwks_client.get_signing_key_from_jwt(token)
                    claims = jwt.decode(
                        token,
                        signing_key.key,
                        algorithms=["RS256"],
                        audience=self.config.audience,
                        issuer=self.config.issuer,
                        options={"verify_signature": True},
                    )
                    return claims

            if self.config.jwt_secret:
                claims = jwt.decode(
                    token,
                    self.config.jwt_secret,
                    algorithms=[self.config.jwt_algorithm],
                    audience=self.config.audience,
                    issuer=self.config.issuer,
                    options={"verify_signature": True},
                )
                return claims

            claims = jwt.decode(token, options={"verify_signature": False})
            return claims

        except jwt.ExpiredSignatureError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has expired",
            )
        except jwt.InvalidTokenError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid token: {str(e)}",
            )

    def _get_roles(self, claims: Dict[str, Any]) -> Set[str]:
        """Extract roles from JWT claims."""
        roles = claims.get(self.config.roles_claim, [])
        if isinstance(roles, str):
            roles = [roles]
        return set(roles)

    def _get_scopes(self, claims: Dict[str, Any]) -> Set[str]:
        """Extract scopes from JWT claims."""
        scopes = claims.get(self.config.scopes_claim, "")
        if isinstance(scopes, str):
            scopes = scopes.split()
        return set(scopes)

    def authorize_tool(
        self,
        tool_name: str,
        claims: Dict[str, Any],
    ) -> bool:
        """
        Check if the user is authorized to use a specific tool.

        Returns True if authorized, raises HTTPException if not.
        """
        permission = self._permissions.get(tool_name)

        if permission is None:
            if self.config.deny_by_default:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Access denied: no permission defined for tool '{tool_name}'",
                )
            return True

        user_roles = self._get_roles(claims)
        user_scopes = self._get_scopes(claims)

        if permission.allowed_roles is not None:
            if not user_roles.intersection(set(permission.allowed_roles)):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Insufficient role for tool '{tool_name}'",
                )

        if permission.allowed_scopes is not None:
            if not set(permission.allowed_scopes).issubset(user_scopes):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Insufficient scope for tool '{tool_name}'",
                )

        if permission.custom_check is not None:
            if not permission.custom_check(claims, tool_name):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Custom authorization failed for tool '{tool_name}'",
                )

        return True

    async def verify(self, request: Request) -> Dict[str, Any]:
        """
        FastAPI dependency for verifying JWT and returning claims.

        Usage:
            ```python
            mcp = FastApiMCP(
                app,
                auth_config=AuthConfig(dependencies=[Depends(auth.verify)])
            )
            ```
        """
        token = self._extract_token(request)
        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing authorization token",
            )

        claims = await self.decode_token(token)
        return claims


def require_roles(*roles: str) -> ToolPermission:
    """Helper to create a role-based permission for a tool."""
    return ToolPermission(tool_name="", allowed_roles=list(roles))


def require_scopes(*scopes: str) -> ToolPermission:
    """Helper to create a scope-based permission for a tool."""
    return ToolPermission(tool_name="", allowed_scopes=list(scopes))
