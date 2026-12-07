"""Demo access policy over the five public legislation categories."""

from backend.schemas import Category, Role

_COMMON = {Category.EQUALITY, Category.LOCALISM}

ROLE_PERMISSIONS = {
    Role.EMPLOYEE: _COMMON,
    Role.HR: _COMMON | {Category.DATA_PROTECTION, Category.INCOME_TAX},
    Role.FINANCE: _COMMON | {Category.FINANCE, Category.INCOME_TAX},
    Role.COMPLIANCE: _COMMON | {Category.DATA_PROTECTION, Category.FINANCE},
    Role.ADMIN: set(Category),
}
