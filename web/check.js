// 판정과 각도 지도 규칙 점검. 브라우저 콘솔에서 await import("./check.js")
import { Coach, judge, TILTS, ZONES, zoneMap } from "./coach.js";
const tags = (rounds, ok) => zoneMap(rounds, ok).map((z) => z.tag).join();
const eq = (a, b) => { if (a !== b) throw new Error(`${a} != ${b}`); };
const high = [3, 3.4, 3, 3, 3], low = [3, 2.6, 3, 3, 3], flat = [3, 3.05, 3, 2.98, 3];
eq(tags([high]), "비슷,후보,비슷,비슷,비슷"); // 한 번으로는 추천하지 않는다
eq(tags([high, high]), "비슷,추천,비슷,비슷,비슷");
eq(tags([high, high], false), "비슷,후보,비슷,비슷,비슷"); // 어둡거나 한쪽 빛
eq(tags([high, low]), "비슷,비슷,비슷,비슷,비슷"); // 두 번이 반대면 판단하지 않는다
eq(tags([low]), "비슷,낮음,비슷,비슷,비슷");
eq(tags([flat, flat]), "비슷,비슷,비슷,비슷,비슷");
eq(ZONES.length, 5);
if (!(zoneMap([high])[1].gain < 0.32 && zoneMap([high])[1].gain > 0.2)) throw new Error("이득을 줄이지 않음");
const c = new Coach({}, null), turn = (yaw, n) => { for (let i = 0; i < n; i++) c.side.push({ yaw }); };
c.phase = "left"; turn(12, 24);
eq(c.hint({ yaw: 15, pitch: 0 }), "조금 더 많이 돌린 사진이 필요해요"); eq(c.hint({ yaw: 25, pitch: 0 }), null);
c.side = []; turn(30, 24);
eq(c.hint({ yaw: 25, pitch: 0 }), "조금 덜 돌린 사진이 필요해요"); eq(c.hint({ yaw: 15, pitch: 0 }), null);
turn(15, 6); eq(c.lacking(1), undefined);
const tilt = (rounds) => zoneMap(rounds, true, TILTS).map((z) => z.tag).join();
eq(tilt([[3, 3, 3.25]]), "비슷,비슷,후보"); eq(tilt([[3, 3, 3.25], [3, 3, 3.25]]), "비슷,비슷,추천"); eq(tilt([[3, 3, 3.3], [3, 3, 3.3]]), "낮음,낮음,추천"); eq(tilt([[3, 3.05, 3]]), "비슷,비슷,비슷");
c.phase = "up"; c.base = -8; // 카메라가 낮아 정면에서도 pitch 가 -8 인 사람
eq(c.hint({ yaw: 0, pitch: -12 }), "턱을 조금 더 들어 주세요"); eq(c.hint({ yaw: 0, pitch: -20 }), null); eq(c.hint({ yaw: 20, pitch: -20 }), "정면을 봐 주세요");
eq(c.hint({ yaw: 0, pitch: -40 }), "너무 많이 움직였어요. 턱을 조금 내려 주세요");
c.phase = "down"; eq(c.hint({ yaw: 0, pitch: 0 }), "턱을 조금 더 내려 주세요"); eq(c.hint({ yaw: 0, pitch: 5 }), null);
c.blind.push({}); c.reset(true); eq(c.blind.length, 1); c.reset(); eq(c.blind.length, 0); // 다른 사람을 잴 때만 고른 기록을 지운다
// 판정: 한 번 잰 0.2점은 약한 판정, 두 번이면 확정. 좌우의 5° 구간이 하나도 안 겹쳐도 비교한다
const ses = { turn: { value: 0.2, se: 0.114 }, light: 0, bright: 100, zones: flat, tilts: [3, 3, 3], swaps: [], shape: [] };
c.sessions = [ses]; eq(c.conclude().verdict, "약한 왼얼사"); eq(c.conclude().index_left.toFixed(0), "93"); eq(c.conclude().score.toFixed(0), "85");
c.sessions = [ses, ses]; eq(c.conclude().verdict, "왼얼사");
c.selfie = { diff: -1, se: 0.1, n_left: 2, n_right: 2 }; eq(c.conclude().verdict, "왼얼사"); // 셀카가 크게 반대여도 판정을 지우지 못하고
c.sessions = [{ ...ses, turn: { value: 0, se: 0.114 } }]; eq(c.conclude().verdict, "차이 거의 없음"); c.selfie = null; // 셀카만으로 판정이 생기지도 않는다
c.sessions = [{ ...ses, turn: { value: -0.1, se: 0.114 } }]; eq(c.conclude().verdict, "오얼 쪽으로 조금 기움"); if (!(c.conclude().score < -38)) throw new Error("점수 부호");
c.sessions = [{ ...ses, swaps: [[0.02, 0.06, 0]] }]; eq(c.conclude().regions.nose.index_left.toFixed(0), "90"); eq(Object.values(c.conclude().regions).map((q) => q.clear).join(), "false,true,false");
c.sessions = [{ ...ses, light: 0.13 }]; eq(c.conclude().light_warning, undefined); c.sessions = [{ ...ses, light: -0.2 }]; eq(c.conclude().light_warning, "오른쪽");
const at = (yaw, s) => Array(6).fill({ yaw, s });
eq(judge([...at(12, 3.2), ...at(22, 3.2), ...at(-17, 3), ...at(-27, 3)]).diff.toFixed(2), "0.20");
const eyes = (h) => { const lm = Array(468).fill([0, 0, 0]); for (const [i, t] of [[133, 159], [362, 386]]) { lm[i] = [10, 0, 0]; lm[t] = [0, h, 0]; } return { lm }; };
c.phase = "left"; eq([3, 3.1, 1, 2.9].map((h) => c.blink(eyes(h))).join(), "false,false,true,false"); // 감은 눈만 건너뛴다
console.log("점검 통과");
