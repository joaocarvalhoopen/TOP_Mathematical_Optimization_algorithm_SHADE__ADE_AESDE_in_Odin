package main

import "core:fmt"

import shade "./shade_ade_aesde_single_thread"

main :: proc ( ) {
    
    fmt.printfln( "\n\nBegin of SHADE ADE-AESDE...\n\n" )
    
    shade.test_shade_ade_aesde_single_thread( )
    
    
    fmt.printfln( "\n\n...end of SHADE ADE-AESDE.\n\n" )
}
