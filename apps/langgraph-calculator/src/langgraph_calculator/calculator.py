"""Python 코드를 실행하지 않고 허용된 사칙연산 수식만 계산합니다."""

import ast
from decimal import Decimal, DecimalException, localcontext


def evaluate(expression: str) -> str:
    """수식을 검사한 뒤 Decimal 결과를 문자열로 반환합니다."""
    # if 수식이 비어 있거나 200자를 초과하면: 입력 오류
    if not expression or len(expression) > 200:
        raise ValueError("수식은 1~200자로 입력해 주세요.")

    # tree ← 수식을 AST 문법 트리로 변환 (Python 코드 실행 없이 파싱)
    try:
        tree = ast.parse(expression, mode="eval")
    # if 문법 분석 실패: 올바른 수식이 아니라는 오류 반환
    except SyntaxError as exc:
        raise ValueError("올바른 사칙연산 수식을 입력해 주세요.") from exc

    # Decimal 계산 컨텍스트를 열어 부동소수점 오차를 줄임
    try:
        with localcontext() as context:
            # 계산 정밀도 ← 유효 숫자 28자리
            context.prec = 28
            # result ← AST의 루트부터 허용된 연산만 재귀적으로 계산
            result = _evaluate_node(tree.body)
    # if 숫자 계산 또는 범위 오류: 계산 실패로 변환
    except (DecimalException, OverflowError) as exc:
        raise ValueError("계산할 수 없는 수식입니다.") from exc

    # if 결과가 유한한 숫자가 아니면: 오류
    if not result.is_finite():
        raise ValueError("유한한 숫자만 계산할 수 있습니다.")
    # 반환 ← 불필요한 끝자리 0 및 지수 표기 없는 숫자 문자열
    return format(result.normalize(), "f")


def _evaluate_node(node: ast.AST) -> Decimal:
    """허용한 숫자·부호·사칙연산 노드만 재귀적으로 계산합니다."""
    # if 정수 또는 실수 상수이면: Decimal로 변환 (bool 제외)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Decimal(str(node.value))
    # if 단항 + 또는 -이면: 피연산자를 재귀 계산하고 부호 적용
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    # if 이항 연산이면: 왼쪽·오른쪽 피연산자를 각각 재귀 계산
    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        # if 덧셈이면: 왼쪽 + 오른쪽 반환
        if isinstance(node.op, ast.Add):
            return left + right
        # if 뺄셈이면: 왼쪽 - 오른쪽 반환
        if isinstance(node.op, ast.Sub):
            return left - right
        # if 곱셈이면: 왼쪽 × 오른쪽 반환
        if isinstance(node.op, ast.Mult):
            return left * right
        # if 나눗셈이면: 분모가 0인지 검사하고 왼쪽 ÷ 오른쪽 반환
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ValueError("0으로 나눌 수 없습니다.")
            return left / right
    # 그 외 노드(함수 호출, 변수, 거듭제곱 등)는 모두 거부
    raise ValueError("괄호, 소수, 사칙연산만 사용할 수 있습니다.")
