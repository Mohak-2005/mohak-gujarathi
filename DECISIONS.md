1. The visit. The technician has one hour at one station next week. Which station, what exactly do they do,
   and what do they check first? Why that station and not the second-best one?
  
Ans:   I would prioritize S07 for a technician visit. According to the maintenance log dated March 26, 2025, its old anemometer cups were cracked and replaced with a different-brand instrument.
       After replacement, many wind-speed readings fell below approximately 3–3.5 km/h for S07. I compared S07 with neighboring stations S05,S06 and S08, which recorded higher wind speeds at corresponding times.
       This suggests a possible calibration or scale problem. I would ask a technician to inspect the anemometer and verify its calibration before applying a correction factor to the data. 

4. Yourleast certain call. Pick the decision in flags.csv you are least sure about. What is the evidence
   each way, and what single piece of information would settle it?

 Ans: My least certain decision is correcting S07's wind speed by multiplying readings by 3.26 after March 26, 2025. 
      The evidence supporting this decision is the persistent drop in wind speed after the anemometer was replaced with a different-brand instrument, as recorded in the maintenance log. 
      S06 and S08 also recorded higher wind speeds at matching timestamps. However, local wind conditions can differ between stations, and the exact correction factor has not been independently verified.




8. By hand. Without code or AI, work out roughly at what UTC time the sun is highest at station S04 on 20
   March 2025. Show your working in a few lines and say what it is useful for here.
  
Ans: S04 lon: 105.146
     Earth rotates 360 degrees in 24 hr, meaning 360/24 = 15 degrees per hour.
     60/15 = 4 minutes per degree
     So, 105.146 x 4 = 420.6 min = 7 hr 1 min
    
  At 0 degrees longitude, the sun is at 12:00.
  Adding 7hr 1min to 12 : 12:00 + 7hr 1min = 19hr 1min

  On 20th March, the real sun is about 7min behind a perfect clock, so noon is 7 mins late.
  Therefore, 19hr 1min + 7min = 19hr 8min

  The highest ghi_wm2 I received was 830 on 20th March at 19:40, which is about 32mins  difference from calculated time.
	
