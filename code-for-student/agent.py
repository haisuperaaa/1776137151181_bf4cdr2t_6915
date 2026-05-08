import json
import re
from typing import Any, Dict, List

from agent_base import (
    ACTION_CLICK,
    ACTION_COMPLETE,
    ACTION_OPEN,
    ACTION_SCROLL,
    ACTION_TYPE,
    AgentInput,
    AgentOutput,
    BaseAgent,
)


class Agent(BaseAgent):
    """GUI Agent implementation for the competition protocol."""

    ACTION_SCHEMA_HINT = (
        "\n你必须只输出一个动作，优先使用以下标准格式之一：\n"
        "CLICK:[[x,y]]\n"
        "TYPE:['text']\n"
        "SCROLL:[[x1,y1],[x2,y2]]\n"
        "OPEN:['app_name']\n"
        "COMPLETE:[]\n"
        "坐标必须是0-1000归一化整数。"
    )

    def _build_system_prompt(self, instruction: str) -> str:
        return (
            "你是移动端 GUI 智能代理。请根据用户目标和当前截图，给出下一步唯一动作。\n"
            f"用户目标：{instruction}\n"
            "要求：\n"
            "1) 每轮只给一个动作；\n"
            "2) 不要输出多余解释；\n"
            "3) 若任务已完成，输出 COMPLETE:[]。"
            + self.ACTION_SCHEMA_HINT
        )

    def generate_messages(self, input_data: AgentInput) -> List[Dict[str, Any]]:
        prompt = self._build_system_prompt(input_data.instruction)
        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._encode_image(input_data.current_image)},
                    }
                ],
            },
        ]

        if input_data.history_actions:
            recent = input_data.history_actions[-5:]
            messages.insert(
                1,
                {
                    "role": "user",
                    "content": f"最近动作历史（供参考）: {json.dumps(recent, ensure_ascii=False)}",
                },
            )
        return messages

    def act(self, input_data: AgentInput) -> AgentOutput:
        messages = self.generate_messages(input_data)
        response = self._call_api(messages, temperature=0)

        content = response.choices[0].message.content or ""
        action, params = self._parse_action(content)

        return AgentOutput(
            action=action,
            parameters=params,
            raw_output=content,
            usage=self.extract_usage_info(response),
        )

    def _parse_action(self, content: str):
        text = content.strip()
        patterns = [
            (ACTION_CLICK, r"CLICK\s*:\s*\[\[\s*(\d+)\s*,\s*(\d+)\s*\]\]"),
            (ACTION_TYPE, r"TYPE\s*:\s*\[(?:'|\")(.+?)(?:'|\")\]"),
            (ACTION_SCROLL, r"SCROLL\s*:\s*\[\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*,\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\]"),
            (ACTION_OPEN, r"OPEN\s*:\s*\[(?:'|\")(.+?)(?:'|\")\]"),
            (ACTION_COMPLETE, r"COMPLETE\s*:\s*\[\]"),
        ]

        for action, pattern in patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if not m:
                continue

            if action == ACTION_CLICK:
                x, y = self._clip_xy(int(m.group(1)), int(m.group(2)))
                return ACTION_CLICK, {"point": [x, y]}
            if action == ACTION_TYPE:
                return ACTION_TYPE, {"text": m.group(1).strip()}
            if action == ACTION_SCROLL:
                x1, y1 = self._clip_xy(int(m.group(1)), int(m.group(2)))
                x2, y2 = self._clip_xy(int(m.group(3)), int(m.group(4)))
                return ACTION_SCROLL, {"start_point": [x1, y1], "end_point": [x2, y2]}
            if action == ACTION_OPEN:
                return ACTION_OPEN, {"app_name": m.group(1).strip()}
            return ACTION_COMPLETE, {}

        return ACTION_COMPLETE, {}

    @staticmethod
    def _clip_xy(x: int, y: int):
        return max(0, min(1000, x)), max(0, min(1000, y))

    def reset(self):
        pass
